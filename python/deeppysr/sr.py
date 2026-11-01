# numpy and pandas are only required when fitting or handling results.
# import lazily inside methods so that constructing the regressor is cheap
import os

_julia_initialized = False

def _initialize_julia():
    global _julia_initialized
    if _julia_initialized:
        return
    
    from juliacall import Main as jl
    # Initialize Julia and load DeepPySR
    # We assume DeepPySR.jl is bundled with the package.
    julia_src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "julia_src"))
    jl.seval('using Pkg')
    jl.Pkg.activate(julia_src_path)
    # Ensure dependencies are installed and precompiled
    jl.Pkg.instantiate()
    jl.Pkg.precompile()
    jl.seval('using DeepPySR, Optim, LineSearches, Random')
    
    # Define a helper function in Julia to ensure proper typing for Options
    jl.seval("""
    function __make_py_options(;kwargs...)
        typed_kwargs = Dict{Symbol, Any}(kwargs)
        
        # Convert PyList to Vector
        if haskey(typed_kwargs, :binary_operators)
            typed_kwargs[:binary_operators] = Vector{Any}(typed_kwargs[:binary_operators])
        end
        if haskey(typed_kwargs, :unary_operators)
            typed_kwargs[:unary_operators] = Vector{Any}(typed_kwargs[:unary_operators])
        end

        # Float32 conversions for specific fields
        f32_fields = (:alpha, :parsimony, :adaptive_parsimony_scaling, 
                      :variable_prune_max, :tournament_selection_p, 
                      :crossover_probability, :perturbation_factor,
                      :dimensional_constraint_penalty, :fraction_replaced,
                      :fraction_replaced_hof, :optimizer_probability,
                      :probability_negate_constant)
        
        for field in f32_fields
            if haskey(typed_kwargs, field) && typed_kwargs[field] !== nothing
                typed_kwargs[field] = Float32(typed_kwargs[field])
            end
        end
        
        return DeepPySR.Options(;typed_kwargs...)
    end
    """)
    _julia_initialized = True

def _get_jl():
    _initialize_julia()
    from juliacall import Main as jl
    return jl


# wrappers for TemplateExpressionSpec and TemplateStructure
class TemplateExpressionSpec:
    """Thin wrapper around :func:`DeepPySR.TemplateExpressionSpec`.

    The Julia constructor expects the ``structure`` argument as a positional
    parameter, but Python users often supply it by name.  This wrapper allows
    both forms; any additional keywords are forwarded directly.
    """

    def __init__(self, *args, **kwargs):
        jl = _get_jl()
        # move `structure` keyword into positional args if provided
        if 'structure' in kwargs:
            struct = kwargs.pop('structure')
            args = (struct,) + args
        self._jl = jl.DeepPySR.TemplateExpressionSpec(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._jl, name)

    def __repr__(self):
        return f"TemplateExpressionSpec({self._jl})"


class TemplateStructure:
    """Wrapper around :func:`DeepPySR.TemplateStructure`.

    Useful when building a :class:`TemplateExpressionSpec` from Python.
    """

    def __init__(self, *args, **kwargs):
        jl = _get_jl()
        self._jl = jl.DeepPySR.TemplateStructure(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._jl, name)

    def __repr__(self):
        return f"TemplateStructure({self._jl})"

try:
    from typing import Literal, Union, Callable, Any
except ImportError:
    # For older python versions
    from typing import Union, Callable, Any
    Literal = Any

class PySRRegressor:
    # defaults replicated from the previous explicit constructor signature
    _DEFAULTS = {
        "model_selection": "best",
        "binary_operators": ["+", "*", "/", "-"],
        "unary_operators": ["cos", "exp"],
        "expression_spec": None,
        "niterations": 100,
        "populations": 31,
        "population_size": 27,
        "max_evals": None,
        "maxsize": 30,
        "maxdepth": None,
        "warmup_maxsize_by": None,
        "timeout_in_seconds": None,
        "constraints": None,
        "nested_constraints": None,
        "elementwise_loss": None,
        "loss_function": None,
        "loss_function_expression": None,
        "loss_scale": "log",
        "complexity_of_operators": None,
        "complexity_of_constants": None,
        "complexity_of_variables": None,
        "complexity_mapping": None,
        "parsimony": 0.0,
        "dimensional_constraint_penalty": None,
        "dimensionless_constants_only": False,
        "use_frequency": True,
        "use_frequency_in_tournament": True,
        "adaptive_parsimony_scaling": 1040.0,
        "alpha": 3.17,
        "annealing": False,
        "early_stop_condition": None,
        "ncycles_per_iteration": 380,
        "fraction_replaced": 0.00036,
        "fraction_replaced_hof": 0.0614,
        "weight_add_node": 2.47,
        "weight_insert_node": 0.0112,
        "weight_delete_node": 0.870,
        "weight_do_nothing": 0.273,
        "weight_mutate_constant": 0.0346,
        "weight_mutate_operator": 0.293,
        "weight_swap_operands": 0.198,
        "weight_rotate_tree": 4.26,
        "weight_randomize": 0.000502,
        "weight_simplify": 0.00209,
        "weight_optimize": 0.0,
        "crossover_probability": 0.0259,
        "skip_mutation_failures": True,
        "migration": True,
        "hof_migration": True,
        "topn": 12,
        "should_simplify": True,
        "should_optimize_constants": True,
        "optimizer_algorithm": "BFGS",
        "optimizer_nrestarts": 2,
        "optimizer_f_calls_limit": None,
        "optimizer_options": None,
        "optimize_probability": 0.14,
        "optimizer_iterations": 8,
        "optimizer_linesearch": "backtracking",
        "perturbation_factor": 0.129,
        "probability_negate_constant": 0.00743,
        "tournament_selection_n": 15,
        "tournament_selection_p": 0.982,
        "parallelism": None,
        "procs": None,
        "cluster_manager": None,
        "heap_size_hint_in_bytes": None,
        "batching": False,
        "batch_size": 50,
        "fast_cycle": False,
        "turbo": False,
        "bumper": False,
        "precision": 32,
        "autodiff_backend": None,
        "random_state": None,
        "deterministic": False,
        "warm_start": False,
        "verbosity": 1,
        "save_to_file": True,
        "update_verbosity": None,
        "print_precision": 5,
        "progress": True,
        "logger_spec": None,
        "input_stream": "stdin",
        "run_id": None,
        "output_directory": None,
        "temp_equation_file": False,
        "tempdir": None,
        "delete_tempfiles": True,
        "update": False,
        "output_jax_format": False,
        "output_torch_format": False,
        "extra_sympy_mappings": None,
        "extra_torch_mappings": None,
        "extra_jax_mappings": None,
        "variable_prune_start": 50,
        "variable_prune_ramp": 150,
        "variable_prune_max": 0.6,
        "denoise": False,
        "select_k_features": None,
        "extra_constants": None,
    }

    def __init__(self, *args, **kwargs):
        # allow passing a single dictionary as positional argument
        if len(args) > 1:
            raise TypeError("PySRRegressor accepts either keyword arguments or a single dict")
        if len(args) == 1:
            if isinstance(args[0], dict):
                # positional dict should override/augment kwargs
                kwargs = {**args[0], **kwargs}
            else:
                raise TypeError("If a positional argument is given it must be a dict of options")

        # populate fields with defaults, overriding with any kwargs
        for k, default in self._DEFAULTS.items():
            setattr(self, k, kwargs.pop(k, default))

        # If verbosity is 0, we should default progress to False
        # unless it was explicitly set to True in the kwargs.
        if self.verbosity == 0 and "progress" not in kwargs:
            self.progress = False

        # ensure operators have sensible defaults if None
        if self.binary_operators is None:
            self.binary_operators = ["+", "*", "/", "-"]
        if self.unary_operators is None:
            self.unary_operators = ["cos", "exp"]

        # Handle extra constants
        self._constant_map = {
            "pi": 3.141592653589793,
            "e": 2.718281828459045,
            "euler_gamma": 0.5772156649015329,
            "c": 299792458.0,
            "G": 6.67430e-11,
            "h": 6.62607015e-34,
            "Na": 6.02214076e23,
            "R": 8.314462618,
        }
        # Add aliases for constants
        self._constant_map.update({
            "euler": self._constant_map["euler_gamma"],
            "euler-mascheroni": self._constant_map["euler_gamma"],
            "speed_of_light": self._constant_map["c"],
            "gravitational_constant": self._constant_map["G"],
            "planck_constant": self._constant_map["h"],
            "avogadro": self._constant_map["Na"],
            "avogadro_number": self._constant_map["Na"],
            "ideal_gas_constant": self._constant_map["R"],
        })

        if self.extra_constants:
            # We add them as unary operators that return the constant value
            # This is a common way to inject fixed constants into the search
            for const_name in self.extra_constants:
                if const_name in self._constant_map:
                    val = self._constant_map[const_name]
                    # and ensure the operator name is a valid Julia identifier
                    julia_op_name = const_name.replace('-', '_')
                    op_def = f"{julia_op_name}(x) = convert(typeof(x), {val})"
                    if op_def not in self.unary_operators:
                        self.unary_operators.append(op_def)
                    
                    # Update complexity of our constant operators to 0 
                    # so that __const_pi(x) has total complexity 1 (same as a variable or constant)
                    if self.complexity_of_operators is None:
                        self.complexity_of_operators = {}
                    self.complexity_of_operators[op_def] = 0
                else:
                    import warnings
                    warnings.warn(f"Constant '{const_name}' not found in predefined constants. Skipping.")

        # store any additional keys for later forwarding to Julia
        self.kwargs = kwargs

        # placeholders for attributes that are set during fit
        self.hall_of_fame_ = None
        self.equations_ = None
        self.options_ = None
        self.best_idx_ = None
        self.nout_ = 1

        # cached search state for warm start (populated when warm_start=True)
        self._warm_state_ = None

    def fit(self, X, y, weights=None, variable_names=None):
        # defer heavy imports until they are actually needed
        import numpy as np
        jl = _get_jl()

        if self.random_state is not None:
            jl.Random.seed_b(self.random_state)

        # Handle operators - they can be either symbols (e.g., "+") or custom functions (e.g., "f(x,y) = ...")
        bin_ops_code_parts = []
        for op in self.binary_operators:
            if "(" in op and "=" in op:
                # Custom function definition - store in Julia and reference by name
                jl.seval(f"__pySR_bin_op_{len(bin_ops_code_parts)} = {op}")
                bin_ops_code_parts.append(jl.seval(f"Main.__pySR_bin_op_{len(bin_ops_code_parts)}"))
            else:
                # Simple operator symbol - map to Julia function
                op_map = {
                    "+": jl.seval("+"),
                    "*": jl.seval("*"),
                    "/": jl.seval("/"),
                    "-": jl.seval("-"),
                    "^": jl.DeepPySR.safe_pow,
                    "cond": jl.DeepPySR.cond,
                    ">": jl.seval(">"),
                    "<": jl.seval("<"),
                    ">=": jl.seval(">="),
                    "<=": jl.seval("<="),
                }
                if op in op_map:
                    bin_ops_code_parts.append(op_map[op])
                else:
                    bin_ops_code_parts.append(jl.seval(op))
        
        una_ops_code_parts = []
        for op in self.unary_operators:
            if "(" in op and "=" in op:
                # Custom function definition
                jl.seval(f"__pySR_una_op_{len(una_ops_code_parts)} = {op}")
                una_ops_code_parts.append(jl.seval(f"Main.__pySR_una_op_{len(una_ops_code_parts)}"))
            else:
                # Simple operator symbol - map to Julia function
                op_map = {
                    "sin": jl.sin,
                    "cos": jl.cos,
                    "exp": jl.exp,
                    "log": jl.DeepPySR.safe_log,
                    "log10": jl.DeepPySR.safe_log10,
                    "log2": jl.DeepPySR.safe_log2,
                    "sqrt": jl.DeepPySR.safe_sqrt,
                    "abs": jl.abs,
                    "tan": jl.tan,
                    "tanh": jl.tanh,
                    "sinh": jl.sinh,
                    "cosh": jl.cosh,
                    "asin": jl.DeepPySR.safe_asin,
                    "acos": jl.DeepPySR.safe_acos,
                    "atan": jl.atan,
                }
                if op in op_map:
                    una_ops_code_parts.append(op_map[op])
                else:
                    una_ops_code_parts.append(jl.seval(op))

        # Map of all possible operators for robust lookup
        full_op_map = {
            "+": jl.seval("+"),
            "*": jl.seval("*"),
            "/": jl.seval("/"),
            "-": jl.seval("-"),
            "^": jl.DeepPySR.safe_pow,
            "pow": jl.DeepPySR.safe_pow,
            "cond": jl.DeepPySR.cond,
            ">": jl.seval(">"),
            "<": jl.seval("<"),
            ">=": jl.seval(">="),
            "<=": jl.seval("<="),
            "sin": jl.sin,
            "cos": jl.cos,
            "exp": jl.exp,
            "log": jl.DeepPySR.safe_log,
            "log10": jl.DeepPySR.safe_log10,
            "log2": jl.DeepPySR.safe_log2,
            "sqrt": jl.DeepPySR.safe_sqrt,
            "abs": jl.abs,
            "tan": jl.tan,
            "tanh": jl.tanh,
            "sinh": jl.sinh,
            "cosh": jl.cosh,
            "asin": jl.DeepPySR.safe_asin,
            "acos": jl.DeepPySR.safe_acos,
            "atan": jl.atan,
        }

        def format_constraints(constraints):
            if constraints is None:
                return jl.nothing
            # DeepPySR.Options expects a Vector of Pairs for constraints
            items = []
            for op, val in constraints.items():
                # Ensure the key is a Julia function if it's a known operator symbol
                jl_op = full_op_map.get(op, op)
                if isinstance(jl_op, str):
                    try:
                        jl_op = jl.seval(jl_op)
                    except:
                        pass
                
                # Build op => (a, b) / op => n inside Julia: a Julia Pair or
                # Tuple returned to Python becomes a Python tuple, so only
                # 1-element Vectors cross back, then get vcat-ed.
                if isinstance(val, (tuple, list)):
                    items.append(jl.seval("(op, a, b) -> Any[op => (a, b)]")(jl_op, *map(int, val)))
                else:
                    items.append(jl.seval("(op, n) -> Any[op => n]")(jl_op, int(val)))
            return jl.seval("vcat")(*items)

        def format_nested_constraints(nested):
            # {"exp": {"exp": 0, "/": 0}} -> [exp => [exp => 0, (/) => 0]], with
            # operator names mapped to the same Julia functions the operator set
            # uses (Options matches them by identity, so string keys never match).
            if nested is None:
                return jl.nothing
            def jl_op(op):
                f = full_op_map.get(op, op)
                return jl.seval(f) if isinstance(f, str) else f
            # A Julia Pair returned to Python becomes a Python tuple, so each
            # pair is made inside Julia and returned in a 1-element Vector
            # (Vectors stay Julia objects), then the Vectors are vcat-ed.
            pair_vec = jl.seval("(a, b) -> Any[a => b]")
            vcat = jl.seval("vcat")
            outer = []
            for op, inner in nested.items():
                inner_vec = vcat(*[pair_vec(jl_op(k), int(v)) for k, v in inner.items()])
                outer.append(pair_vec(jl_op(op), inner_vec))
            return vcat(*outer)

        def format_complexity(complexity):
            if complexity is None:
                return jl.nothing
            if isinstance(complexity, dict):
                items = []
                for op, val in complexity.items():
                    jl_op = full_op_map.get(op, op)
                    if isinstance(jl_op, str):
                        try:
                            jl_op = jl.seval(jl_op)
                        except:
                            pass
                    items.append(jl.Pair(jl_op, float(val)))
                return jl.seval("vcat")(items)
            return complexity

        def format_optimizer_options(options):
            if options is None:
                return jl.nothing
            return jl.NamedTuple(options)

        def format_optimizer_algorithm(algo, linesearch):
            ls_map = {
                "hagerzhang": jl.LineSearches.HagerZhang(),
                "backtracking": jl.LineSearches.BackTracking(),
                "morethuente": jl.LineSearches.MoreThuente(),
                "strongwolfe": jl.LineSearches.StrongWolfe(),
            }
            ls = ls_map.get(linesearch, jl.LineSearches.BackTracking())
            if algo == "BFGS":
                return jl.Optim.BFGS(linesearch=ls)
            else:
                return jl.Optim.NelderMead()

        def to_jl(val):
            if val is None:
                return jl.nothing
            return val

        def to_f32(val):
            if val is None or (isinstance(val, str) and val.lower() == "nothing"):
                return jl.nothing
            return float(val)

        def to_cond(val):
            if val is None or (isinstance(val, str) and val.lower() == "nothing"):
                return jl.nothing
            if isinstance(val, str):
                return jl.seval(val)
            return val

        mutation_weights = jl.DeepPySR.MutationWeights(
            mutate_constant=float(self.weight_mutate_constant),
            mutate_operator=float(self.weight_mutate_operator),
            add_node=float(self.weight_add_node),
            insert_node=float(self.weight_insert_node),
            delete_node=float(self.weight_delete_node),
            simplify=float(self.weight_simplify),
            randomize=float(self.weight_randomize),
            do_nothing=float(self.weight_do_nothing),
        )

        options_kwargs = {
            "binary_operators": bin_ops_code_parts,
            "unary_operators": una_ops_code_parts,
            "maxsize": int(self.maxsize),
            "maxdepth": to_jl(self.maxdepth),
            "populations": int(self.populations),
            "population_size": int(self.population_size),
            "ncycles_per_iteration": int(self.ncycles_per_iteration),
            "alpha": to_f32(self.alpha),
            "annealing": to_jl(self.annealing),
            "batching": to_jl(self.batching),
            "batch_size": int(self.batch_size),
            "verbosity": to_jl(self.verbosity),
            "parsimony": to_f32(self.parsimony),
            "adaptive_parsimony_scaling": to_f32(self.adaptive_parsimony_scaling),
            "variable_prune_start": int(self.variable_prune_start),
            "variable_prune_ramp": int(self.variable_prune_ramp),
            "variable_prune_max": to_f32(self.variable_prune_max),
            "tournament_selection_n": int(self.tournament_selection_n),
            "tournament_selection_p": to_f32(self.tournament_selection_p),
            "crossover_probability": to_f32(self.crossover_probability),
            "perturbation_factor": to_f32(self.perturbation_factor),
            "mutation_weights": mutation_weights,
            "constraints": format_constraints(self.constraints),
            "nested_constraints": format_nested_constraints(self.nested_constraints),
            "elementwise_loss": to_cond(self.elementwise_loss),
            "loss_function": to_cond(self.loss_function),
            "loss_function_expression": to_cond(self.loss_function_expression),
            "loss_scale": jl.Symbol(self.loss_scale),
            "complexity_of_operators": format_complexity(self.complexity_of_operators),
            "complexity_of_constants": to_f32(self.complexity_of_constants),
            "complexity_of_variables": to_f32(self.complexity_of_variables),
            "dimensional_constraint_penalty": to_f32(self.dimensional_constraint_penalty),
            "dimensionless_constants_only": to_jl(self.dimensionless_constants_only),
            "use_frequency": to_jl(self.use_frequency),
            "use_frequency_in_tournament": to_jl(self.use_frequency_in_tournament),
            "fraction_replaced": to_f32(self.fraction_replaced),
            "fraction_replaced_hof": to_f32(self.fraction_replaced_hof),
            "topn": int(self.topn),
            "should_simplify": to_jl(self.should_simplify),
            "should_optimize_constants": to_jl(self.should_optimize_constants),
            "optimizer_algorithm": format_optimizer_algorithm(self.optimizer_algorithm, self.optimizer_linesearch),
            "optimizer_nrestarts": int(self.optimizer_nrestarts),
            "optimizer_probability": to_f32(self.optimize_probability),
            "optimizer_iterations": int(self.optimizer_iterations),
            "optimizer_f_calls_limit": to_jl(self.optimizer_f_calls_limit),
            "optimizer_options": format_optimizer_options(self.optimizer_options),
            "probability_negate_constant": to_f32(self.probability_negate_constant),
            "migration": to_jl(self.migration),
            "hof_migration": to_jl(self.hof_migration),
            "skip_mutation_failures": to_jl(self.skip_mutation_failures),
            "deterministic": to_jl(self.deterministic),
            "timeout_in_seconds": to_f32(self.timeout_in_seconds),
            "max_evals": to_jl(self.max_evals),
            "progress": to_jl(self.progress),
            "save_to_file": to_jl(self.save_to_file),
            "print_precision": int(self.print_precision),
            "output_directory": to_jl(self.output_directory),
            "early_stop_condition": to_cond(getattr(self, "early_stop_condition", None)),
            "variable_prune_start": int(self.variable_prune_start),
            "variable_prune_ramp": int(self.variable_prune_ramp),
            "variable_prune_max": to_f32(self.variable_prune_max),
        }
        
        # add extra kwargs
        for k, v in self.kwargs.items():
            options_kwargs[k] = to_jl(v)

        self.options_ = jl.seval("Main.__make_py_options")(**options_kwargs)

        X_jl = np.ascontiguousarray(X).T # Julia expects (n_features, n_samples)
        y_jl = np.ascontiguousarray(y)
        if y_jl.ndim == 1:
            self.nout_ = 1
        else:
            self.nout_ = y_jl.shape[1]
            y_jl = y_jl.T # Julia expects (n_out, n_samples)
        
        if weights is not None:
            weights_jl = np.ascontiguousarray(weights)
            if weights_jl.ndim == 2:
                weights_jl = weights_jl.T
        else:
            weights_jl = None

        # Handle parallelism
        parallelism_jl = self.parallelism
        if parallelism_jl is None:
            parallelism_jl = jl.Symbol("multithreading")
        elif parallelism_jl == "serial":
            parallelism_jl = jl.Symbol("serial")
        elif parallelism_jl == "multithreading":
            parallelism_jl = jl.Symbol("multithreading")
        elif parallelism_jl == "multiprocessing":
            parallelism_jl = jl.Symbol("multiprocessing")
        
        if isinstance(parallelism_jl, str) and parallelism_jl.startswith(":"):
            parallelism_jl = jl.Symbol(parallelism_jl[1:])

        # Call equation_search
        jl_v_names = variable_names
        if variable_names is not None:
            # Explicitly convert to Julia Vector{String} to avoid PyList{Any} TypeErrors
            # in DeepPySR.equation_search
            jl_v_names = jl.Vector[jl.String]([str(n) for n in variable_names])

        # Determine saved_state for warm start
        saved_state = jl.nothing
        if self.warm_start and self._warm_state_ is not None:
            saved_state = self._warm_state_

        # When warm_start is enabled we ask Julia to return the full search
        # state (populations + hall-of-fame) so we can resume from it on the
        # next call to fit().
        result = jl.DeepPySR.equation_search(
            X_jl, y_jl, weights=weights_jl,
            niterations=self.niterations,
            options=self.options_,
            parallelism=parallelism_jl,
            variable_names=jl_v_names,
            saved_state=saved_state,
            return_state=self.warm_start,
        )

        if self.warm_start:
            # result is a (pops, hof) tuple; cache it for future fit() calls
            self._warm_state_ = result
            self.hall_of_fame_ = result[1]  # index 1 = hof (Julia 1-based via juliacall)
        else:
            self.hall_of_fame_ = result

        self._process_results()
        return self

    def _process_results(self):
        # Extract results from hall_of_fame
        # defer heavy imports until they are actually needed
        import numpy as np
        import pandas as pd
        jl = _get_jl()

        if self.nout_ > 1:
            self.hall_of_fame_list_ = self.hall_of_fame_
            self.equations_ = []
            self.best_idx_ = []
            for i in range(self.nout_):
                hof = self.hall_of_fame_list_[i]
                equations = self._process_hof(hof)
                self.equations_.append(equations)
                self.best_idx_.append(self._get_best_idx(equations))
        else:
            self.equations_ = self._process_hof(self.hall_of_fame_)
            self.best_idx_ = self._get_best_idx(self.equations_)

    def _process_hof(self, hof):
        import numpy as np
        import pandas as pd
        jl = _get_jl()
        dominating = jl.DeepPySR.calculate_pareto_frontier(hof)
        
        results = []
        for member in dominating:
            complexity = jl.DeepPySR.compute_complexity(member, self.options_)
            loss = member.loss
            score = 0.0 # Placeholder for score
            equation = jl.DeepPySR.string_tree(member.tree, self.options_)
            results.append({
                "complexity": complexity,
                "loss": loss,
                "score": score,
                "equation": equation,
                "member": member # Keep reference to Julia object
            })
        
        df = pd.DataFrame(results)

        # Calculate score (e.g., -d(log loss)/d(complexity))
        if len(df) > 1:
            for i in range(1, len(df)):
                delta_c = df.loc[i, "complexity"] - df.loc[i-1, "complexity"]
                if delta_c > 0:
                    loss_i = df.loc[i, "loss"]
                    loss_prev = df.loc[i-1, "loss"]
                    # Avoid log(0)
                    eps = 1e-10
                    score = -(np.log(loss_i + eps) - np.log(loss_prev + eps)) / delta_c
                    df.loc[i, "score"] = score
        return df

    def _get_best_idx(self, equations):
        # Determine best index based on model_selection
        if self.model_selection == "best":
            # Typically "best" is highest score, but we should have a default
            return equations["score"].idxmax()
        elif self.model_selection == "accuracy":
            # Lowest loss
            return equations["loss"].idxmin()
        elif self.model_selection == "score":
            return equations["score"].idxmax()
        else:
            return len(equations) - 1

    def predict(self, X, index=None):
        if self.equations_ is None:
            raise ValueError("Regressor has not been fitted yet.")
        
        import numpy as np
        jl = _get_jl()
        X_jl = np.ascontiguousarray(X).T

        if self.nout_ > 1:
            if index is None:
                index = self.best_idx_
            
            outputs = []
            for i in range(self.nout_):
                idx = index[i] if isinstance(index, list) else index
                best_member = self.equations_[i].loc[idx]["member"]
                output, did_succeed = jl.DeepPySR.eval_tree_array(best_member.tree, X_jl, self.options_)
                outputs.append(np.array(output))
            
            return np.stack(outputs, axis=1)
        else:
            if index is None:
                index = self.best_idx_
                
            best_member = self.equations_.loc[index]["member"]
            output, did_succeed = jl.DeepPySR.eval_tree_array(best_member.tree, X_jl, self.options_)
            return np.array(output)

    def sympy(self, index=None):
        if self.equations_ is None:
            raise ValueError("Regressor has not been fitted yet.")

        if self.nout_ > 1:
            if index is None:
                index = self.best_idx_
            
            return [self._get_sympy(i, index[i] if isinstance(index, list) else index) for i in range(self.nout_)]
        else:
            if index is None:
                index = self.best_idx_
            return self._get_sympy(None, index)

    def _get_sympy(self, i, index):
        if i is not None:
            equation_df = self.equations_[i]
        else:
            equation_df = self.equations_
        
        equation_str = equation_df.loc[index]["equation"]
        
        # Replace our custom constants with their original names before sympification
        if self.extra_constants:
            import re
            for const_name in self.extra_constants:
                clean_name = const_name.replace('-', '_')
                # The equation string from Julia will have pi(x1)
                # We want to replace it with pi
                equation_str = re.sub(rf'\b{clean_name}\([^)]+\)', clean_name, equation_str)

        import sympy as sp
        # Try to parse the equation string into a sympy expression
        # DeepPySR string format might need some cleanup for sympy
        # e.g., ^ to ** and x2 to x1 if it's the second variable but sympy expects x0, x1...
        # Actually DeepPySR uses x1, x2, x3... (1-based from Julia)
        # Sympy/DeepPySR expects x0, x1, x2... (0-based)
        equation_str = equation_str.replace('^', '**')
        expr = sp.sympify(equation_str)
        
        # Replace x1 -> x0, x2 -> x1, etc.
        # Find all symbols starting with x followed by digits
        import re
        symbols = [s for s in expr.free_symbols if re.match(r'^x\d+$', str(s))]
        
        mapping = {}
        for s in symbols:
            match = re.match(r'^x(\d+)$', str(s))
            if match:
                idx = int(match.group(1))
                if idx > 0:
                    mapping[s] = sp.Symbol(f'x{idx-1}')
                else:
                    mapping[s] = s
        
        return expr.xreplace(mapping)

    def get_best_equation(self):
        if self.equations_ is None:
            return None
        if self.nout_ > 1:
            return [self.equations_[i].loc[self.best_idx_[i]]["equation"] for i in range(self.nout_)]
        return self.equations_.loc[self.best_idx_]["equation"]
