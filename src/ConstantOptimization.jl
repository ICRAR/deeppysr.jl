module ConstantOptimizationModule

using Random: AbstractRNG, default_rng
using LineSearches: LineSearches
using Optim: Optim
using LsqFit: curve_fit
using LossFunctions: SupervisedLoss, L2DistLoss
using Sobol: SobolSeq, next!
using LatinHypercubeSampling: randomLHC, scaleLHC
using ADTypes: AbstractADType, AutoEnzyme
using DifferentiationInterface: value_and_gradient, prepare_gradient
using DynamicExpressions:
    AbstractExpression,
    Expression,
    count_scalar_constants,
    get_scalar_constants,
    set_scalar_constants!,
    extract_gradient
using DispatchDoctor: @unstable
using ..CoreModule:
    AbstractOptions, Dataset, DATA_TYPE, LOSS_TYPE, specialized_options, dataset_fraction
using ..UtilsModule: get_birth_order, PerTaskCache, stable_get!
using ..LossFunctionsModule: eval_loss, loss_to_cost
using ..PopMemberModule: PopMember

function can_optimize(::AbstractExpression{T}, options) where {T}
    return can_optimize(T, options)
end
function can_optimize(::Type{T}, _) where {T<:Number}
    return true
end

@unstable function optimize_constants(
    dataset::Dataset{T,L},
    member::P,
    options::AbstractOptions;
    rng::AbstractRNG=default_rng(),
)::Tuple{P,Float64} where {T<:DATA_TYPE,L<:LOSS_TYPE,P<:PopMember{T,L}}
    can_optimize(member.tree, options) || return (member, 0.0)
    nconst = count_constants_for_optimization(member.tree)
    nconst == 0 && return (member, 0.0)
    if nconst == 1 && !(T <: Complex)
        algorithm = Optim.Newton(; linesearch=LineSearches.BackTracking())
        return _optimize_constants(
            dataset,
            member,
            specialized_options(options),
            algorithm,
            options.optimizer_options,
            rng,
        )
    end
    return _optimize_constants(
        dataset,
        member,
        specialized_options(options),
        # We use specialized options here due to Enzyme being
        # more particular about dynamic dispatch
        options.optimizer_algorithm,
        options.optimizer_options,
        rng,
    )
end

"""How many constants will be optimized."""
count_constants_for_optimization(ex::Expression) = count_scalar_constants(ex)

function _optimize_constants(
    dataset, member::P, options, algorithm, optimizer_options, rng
)::Tuple{P,Float64} where {T,L,P<:PopMember{T,L}}
    tree = member.tree
    x0, refs = get_scalar_constants(tree)
    @assert count_constants_for_optimization(tree) == length(x0)
    ctx = EvaluatorContext(dataset, options)
    f = Evaluator(tree, refs, ctx)
    fg! = GradEvaluator(f, options.autodiff_backend)
    return _optimize_constants_inner(
        f, fg!, x0, refs, dataset, member, options, algorithm, optimizer_options, rng
    )
end
function _optimize_constants_inner(
    f::F, fg!::G, x0, refs, dataset, member::P, options, algorithm, optimizer_options, rng
)::Tuple{P,Float64} where {F,G,T,L,P<:PopMember{T,L}}
    use_lm = (algorithm == "LM") && (options.elementwise_loss isa SupervisedLoss) && (options.elementwise_loss isa L2DistLoss)
    
    obj = if algorithm isa Optim.Newton || options.autodiff_backend === nothing
        f
    else
        Optim.only_fg!(fg!)
    end
    baseline = f(x0)
    
    result_minimizer = copy(x0)
    result_minimum = baseline

    if !use_lm
        opt_result = Optim.optimize(obj, x0, algorithm, optimizer_options)
        result_minimum = opt_result.minimum
        result_minimizer .= opt_result.minimizer
        num_evals = opt_result.f_calls * dataset_fraction(dataset)
    else
        # residual model for LsqFit
        function model(X, p)
            set_scalar_constants!(member.tree, p, refs)
            out, completion = eval_tree_array(member.tree, X, options)
            return out
        end
        lsq_fit_result = curve_fit(model, dataset.X, dataset.y, x0)
        result_minimum = sum(abs2, lsq_fit_result.resid) / length(dataset.y)
        result_minimizer .= lsq_fit_result.param
        num_evals = 1.0 # Approximate
    end

    # Try other initial conditions:
    if options.optimizer_nrestarts > 0
        n_restarts = options.optimizer_nrestarts
        d = length(x0)
        
        restart_points = if options.optimizer_restart_strategy === :sobol
            s = SobolSeq(d)
            [next!(s) for _ in 1:n_restarts]
        elseif options.optimizer_restart_strategy === :lhs
            lhc = randomLHC(n_restarts, d)
            scaled = scaleLHC(lhc, [(0.0, 1.0) for _ in 1:d])
            [scaled[i, :] for i in 1:n_restarts]
        else
            nothing
        end

        for i in 1:n_restarts
            xt = if restart_points !== nothing
                # Scale [0, 1] to [-10, 10] or around x0?
                # Let's use [-10, 10] as it covers a good range for most constants.
                T.(-10.0 .+ 20.0 .* restart_points[i])
            else
                eps = randn(rng, T, size(x0)...)
                @. x0 * (T(1) + T(1//2) * eps)
            end

            if !use_lm
                tmpresult = Optim.optimize(obj, xt, algorithm, optimizer_options)
                num_evals += tmpresult.f_calls * dataset_fraction(dataset)
                if tmpresult.minimum < result_minimum
                    result_minimum = tmpresult.minimum
                    result_minimizer .= tmpresult.minimizer
                end
            else
                tmplsq = curve_fit(model, dataset.X, dataset.y, xt)
                tmp_min = sum(abs2, tmplsq.resid) / length(dataset.y)
                if tmp_min < result_minimum
                    result_minimum = tmp_min
                    result_minimizer .= tmplsq.param
                end
                num_evals += 1.0
            end
        end
    end

    if result_minimum < baseline
        set_scalar_constants!(member.tree, result_minimizer, refs)
        member.loss = f(result_minimizer; regularization=true)
        member.cost = loss_to_cost(
            member.loss,
            dataset.use_baseline,
            dataset.baseline_loss,
            member,
            options,
            nothing,
            dataset,
        )
        member.birth = get_birth_order(; deterministic=options.deterministic)
        num_evals += dataset_fraction(dataset)
    else
        # Reset to original state
        set_scalar_constants!(member.tree, x0, refs)
    end

    return member, num_evals
end

struct EvaluatorContext{D<:Dataset,O<:AbstractOptions} <: Function
    dataset::D
    options::O
end
function (c::EvaluatorContext)(tree; regularization=false)
    return eval_loss(tree, c.dataset, c.options; regularization)
end

struct Evaluator{N<:AbstractExpression,R,C<:EvaluatorContext} <: Function
    tree::N
    refs::R
    ctx::C
end
function (e::Evaluator)(x::AbstractVector; regularization=false)
    set_scalar_constants!(e.tree, x, e.refs)
    return e.ctx(e.tree; regularization)
end

struct GradEvaluator{E<:Evaluator,AD<:Union{Nothing,AbstractADType},PR,EX} <: Function
    e::E
    prep::PR
    backend::AD
    extra::EX
end
@unstable function GradEvaluator(e::Evaluator, backend)
    prep = isnothing(backend) ? nothing : _cached_prep(e.ctx, backend, e.tree)
    return GradEvaluator(e, prep, backend, nothing)
end

const CachedPrep = PerTaskCache{Dict{UInt,Any}}()

@unstable function _cached_prep(ctx, backend, example_tree)
    # We avoid hashing on the tree _value_ because it should not
    # affect the prep. We want to cache as much as possible!
    key = hash((ctx, backend, typeof(example_tree)))
    stable_get!(CachedPrep[], key) do
        prepare_gradient(ctx, backend, example_tree)
    end
end

function (g::GradEvaluator{<:Any,AD})(_, G, x::AbstractVector) where {AD}
    AD isa AutoEnzyme && error("Please load the `Enzyme.jl` package.")
    set_scalar_constants!(g.e.tree, x, g.e.refs)
    maybe_prep = isnothing(g.prep) ? () : (g.prep,)
    (val, grad) = value_and_gradient(g.e.ctx, maybe_prep..., g.backend, g.e.tree)
    if G !== nothing && grad !== nothing
        G .= extract_gradient(grad, g.e.tree)
    end
    return val
end

end
