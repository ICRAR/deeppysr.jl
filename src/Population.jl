module PopulationModule

using StatsBase: StatsBase
using Random: shuffle, rand
using DispatchDoctor: @unstable
using DynamicExpressions: AbstractExpression, string_tree, parse_expression, with_type_parameters, eval_tree_array
using ..CoreModule: AbstractOptions, Options, Dataset, RecordType, DATA_TYPE, LOSS_TYPE
using ..ComplexityModule: compute_complexity
using ..LossFunctionsModule: eval_cost, update_baseline_loss!
using ..AdaptiveParsimonyModule: RunningSearchStatistics
using ..MutationFunctionsModule: gen_random_tree
using ..PopMemberModule: PopMember
using ..UtilsModule: bottomk_fast, argmin_fast, PerTaskCache
# A list of members of the population, with easy constructors,
#  which allow for random generation of new populations
struct Population{T<:DATA_TYPE,L<:LOSS_TYPE,N<:AbstractExpression{T}}
    members::Array{PopMember{T,L,N},1}
    n::Int
end
"""
    Population(pop::Array{PopMember{T,L}, 1})

Create population from list of PopMembers.
"""
function Population(pop::Vector{<:PopMember})
    return Population(pop, size(pop, 1))
end

"""
    Population(dataset::Dataset{T,L};
               population_size, nlength::Int=3, options::AbstractOptions,
               nfeatures::Int)

Create random population and evaluate them on the dataset.
"""
function Population(
    dataset::Dataset{T,L};
    options::AbstractOptions,
    population_size=nothing,
    nlength::Int=3,
    nfeatures::Int,
    npop=nothing,
) where {T,L}
    @assert (population_size !== nothing) ⊻ (npop !== nothing)
    population_size = if npop === nothing
        population_size
    else
        npop
    end
    members = [
        PopMember(
            dataset,
            gen_random_tree(nlength, options, nfeatures, T),
            options;
            parent=-1,
            deterministic=options.deterministic,
        ) for _ in 1:population_size
    ]

    # Seed first member to use all features (e.g., x1 + x2 + ...)
    if nfeatures > 0 && hasproperty(options, :variable_prune_max) && options.variable_prune_max > 0.0
        varnames = dataset.variable_names[1:nfeatures]
        guess = join(varnames, " + ")
        parsed = parse_expression(
            guess;
            operators=options.operators,
            variable_names=dataset.variable_names,
            node_type=with_type_parameters(options.node_type, T),
            expression_type=options.expression_type,
        )
        try
            seed_member = PopMember(dataset, parsed, options; parent=-1, deterministic=options.deterministic)
            members[1] = seed_member
        catch
            # If parsing fails for whatever reason, fall back to random population
        end
    end

    return Population(members, population_size)
end
"""
    Population(X::AbstractMatrix{T}, y::AbstractVector{T};
               population_size, nlength::Int=3,
               options::AbstractOptions, nfeatures::Int,
               loss_type::Type=Nothing)

Create random population and score them on the dataset.
"""
@unstable function Population(
    X::AbstractMatrix{T},
    y::AbstractVector{T};
    population_size=nothing,
    nlength::Int=3,
    options::AbstractOptions,
    nfeatures::Int,
    loss_type::Type{L}=Nothing,
    npop=nothing,
) where {T<:DATA_TYPE,L}
    @assert (population_size !== nothing) ⊻ (npop !== nothing)
    population_size = if npop === nothing
        population_size
    else
        npop
    end
    dataset = Dataset(X, y, L)
    update_baseline_loss!(dataset, options)
    return Population(
        dataset; population_size=population_size, options=options, nfeatures=nfeatures
    )
end

function Base.copy(pop::P)::P where {T,L,N,P<:Population{T,L,N}}
    copied_members = Vector{PopMember{T,L,N}}(undef, pop.n)
    Threads.@threads for i in 1:(pop.n)
        copied_members[i] = copy(pop.members[i])
    end
    return Population(copied_members)
end

# Sample random members of the population, and make a new one
function sample_pop(pop::P, options::AbstractOptions)::P where {P<:Population}
    return Population(
        StatsBase.sample(pop.members, options.tournament_selection_n; replace=false)
    )
end

# Sample the population, and get the best member from that sample
function best_of_sample(
    pop::Population{T,L,N},
    dataset::Union{Dataset{T,L},Nothing},
    running_search_statistics::RunningSearchStatistics,
    options::AbstractOptions,
) where {T,L,N}
    sample = sample_pop(pop, options)
    return copy(_best_of_sample(sample.members, dataset, running_search_statistics, options))
end
function best_of_sample(
    pop::Population{T,L,N},
    running_search_statistics::RunningSearchStatistics,
    options::AbstractOptions,
) where {T,L,N}
    return best_of_sample(pop, nothing, running_search_statistics, options)
end

function _best_of_sample(
    members::Vector{P},
    dataset::Union{Dataset{T,L},Nothing},
    running_search_statistics::RunningSearchStatistics,
    options::AbstractOptions,
) where {T,L,P<:PopMember{T,L}}
    n = length(members)
    if n == 0
        return error("Tournament selection on empty sample")
    end
    if n == 1
        return members[1]
    end

    if options.use_lexicase && dataset !== nothing
        candidates = collect(1:n)
        # Evaluate all members in tournament on entire dataset
        predictions = [eval_tree_array(members[i].tree, dataset.X, options)[1] for i in 1:n]
        
        cases = shuffle(1:dataset.n)
        for case in cases
            losses = [options.elementwise_loss(predictions[i][case], dataset.y[case]) for i in candidates]
            best_loss = minimum(losses)
            # Epsilon-Lexicase
            epsilon = 1e-6
            candidates = candidates[losses .<= (best_loss + L(epsilon))]
            if length(candidates) == 1
                return members[candidates[1]]
            end
        end
        return members[rand(candidates)]
    end

    if options.use_nsga2
        # Objectives: loss, complexity
        ranks = ones(Int, n)
        losses = [m.loss for m in members]
        complexities = [compute_complexity(m, options) for m in members]
        
        # Dominance count
        for i in 1:n, j in 1:n
            if i == j continue end
            if (losses[j] <= losses[i] && complexities[j] <= complexities[i]) &&
               (losses[j] < losses[i] || complexities[j] < complexities[i])
                ranks[i] += 1
            end
        end
        
        # Best rank
        best_rank = minimum(ranks)
        top_candidates = findall(r -> r == best_rank, ranks)
        if length(top_candidates) == 1
            return members[top_candidates[1]]
        end
        
        # Crowding Distance for those with best rank
        if length(top_candidates) > 2
            subset_losses = losses[top_candidates]
            subset_complexities = complexities[top_candidates]
            
            dist = zeros(Float64, length(top_candidates))
            
            # Loss objective
            idx1 = sortperm(subset_losses)
            dist[idx1[1]] = dist[idx1[end]] = Inf
            range1 = subset_losses[idx1[end]] - subset_losses[idx1[1]]
            if range1 > 0
                for j in 2:(length(top_candidates)-1)
                    dist[idx1[j]] += (subset_losses[idx1[j+1]] - subset_losses[idx1[j-1]]) / range1
                end
            end
            
            # Complexity objective
            idx2 = sortperm(subset_complexities)
            dist[idx2[1]] = dist[idx2[end]] = Inf
            range2 = Float64(subset_complexities[idx2[end]] - subset_complexities[idx2[1]])
            if range2 > 0
                for j in 2:(length(top_candidates)-1)
                    dist[idx2[j]] += (subset_complexities[idx2[j+1]] - subset_complexities[idx2[j-1]]) / range2
                end
            end
            
            best_idx = argmax(dist)
            return members[top_candidates[best_idx]]
        else
            return members[rand(top_candidates)]
        end
    end

    # Standard tournament selection
    p = options.tournament_selection_p
    adjusted_costs = Vector{L}(undef, n)
    if options.use_frequency_in_tournament
        adaptive_parsimony_scaling = L(options.adaptive_parsimony_scaling)
        for i in 1:n
            member = members[i]
            size = compute_complexity(member, options)
            frequency = if (0 < size <= options.maxsize)
                L(running_search_statistics.normalized_frequencies[size])
            else
                L(0)
            end
            adjusted_costs[i] = member.cost * exp(adaptive_parsimony_scaling * frequency)
        end
    else
        map!(_get_cost, adjusted_costs, members)
    end

    chosen_idx = if p == 1.0
        argmin_fast(adjusted_costs)
    else
        tournament_winner = StatsBase.sample(get_tournament_selection_weights(options))
        if tournament_winner == 1
            argmin_fast(adjusted_costs)
        else
            bottomk_fast(adjusted_costs, tournament_winner)[2][end]
        end
    end
    return members[chosen_idx]
end
function _best_of_sample(
    members::Vector{P},
    running_search_statistics::RunningSearchStatistics,
    options::AbstractOptions,
) where {T,L,P<:PopMember{T,L}}
    return _best_of_sample(members, nothing, running_search_statistics, options)
end
_get_cost(member::PopMember) = member.cost

const CACHED_WEIGHTS =
    let init_k = collect(0:5),
        init_prob_each = 0.5f0 * (1 - 0.5f0) .^ init_k,
        test_weights = StatsBase.Weights(init_prob_each, sum(init_prob_each))

        PerTaskCache{Dict{Tuple{Int,Float32},typeof(test_weights)}}()
    end

@unstable function get_tournament_selection_weights(@nospecialize(options::AbstractOptions))
    n = options.tournament_selection_n::Int
    p = options.tournament_selection_p::Float32
    # Computing the weights for the tournament becomes quite expensive,
    return get!(CACHED_WEIGHTS[], (n, p)) do
        k = collect(0:(n - 1))
        prob_each = p * ((1 - p) .^ k)

        return StatsBase.Weights(prob_each, sum(prob_each))
    end
end

function finalize_costs(
    dataset::Dataset{T,L}, pop::P, options::AbstractOptions
)::Tuple{P,Float64} where {T,L,P<:Population{T,L}}
    need_recalculate = options.batching
    num_evals = 0.0
    if need_recalculate
        for member in 1:(pop.n)
            cost, loss = eval_cost(dataset, pop.members[member], options)
            pop.members[member].cost = cost
            pop.members[member].loss = loss
        end
        num_evals += pop.n
    end
    return (pop, num_evals)
end

# Return best 10 examples
function best_sub_pop(pop::P; topn::Int=10)::P where {P<:Population}
    best_idx = sortperm([pop.members[member].cost for member in 1:(pop.n)])
    topn = min(topn, pop.n)
    return Population(pop.members[best_idx[1:topn]])
end

function record_population(pop::Population, options::AbstractOptions)::RecordType
    return RecordType(
        "population" => [
            RecordType(
                "tree" => string_tree(member.tree, options; pretty=false),
                "loss" => member.loss,
                "cost" => member.cost,
                "complexity" => compute_complexity(member, options),
                "birth" => member.birth,
                "ref" => member.ref,
                "parent" => member.parent,
            ) for member in pop.members
        ],
        "time" => time(),
    )
end

end
