# numpy and pandas are only required when fitting or handling results.
# import lazily inside methods so that constructing the regressor is cheap
from juliacall import Main as jl
import os
import numpy as np
import pandas as pd


# wrappers for TemplateExpressionSpec and TemplateStructure
class TemplateExpressionSpec:
    """Thin wrapper around :func:`MyPySR.TemplateExpressionSpec`.

    The Julia constructor expects the ``structure`` argument as a positional
    parameter, but Python users often supply it by name.  This wrapper allows
    both forms; any additional keywords are forwarded directly.
    """

    def __init__(self, *args, **kwargs):
        # move `structure` keyword into positional args if provided
        if 'structure' in kwargs:
            struct = kwargs.pop('structure')
            args = (struct,) + args
        self._jl = jl.MyPySR.TemplateExpressionSpec(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._jl, name)

    def __repr__(self):
        return f"TemplateExpressionSpec({self._jl})"


class TemplateStructure:
    """Wrapper around :func:`MyPySR.TemplateStructure`.

    Useful when building a :class:`TemplateExpressionSpec` from Python.
    """

    def __init__(self, *args, **kwargs):
        self._jl = jl.MyPySR.TemplateStructure(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._jl, name)

    def __repr__(self):
        return f"TemplateStructure({self._jl})"


# Initialize Julia and load MyPySR
# We assume MyPySR.jl is bundled with the package.
julia_src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "julia_src"))
jl.seval('using Pkg')
jl.Pkg.activate(julia_src_path)
# Ensure dependencies are installed
if not os.path.exists(os.path.join(julia_src_path, "Manifest.toml")):
    jl.Pkg.instantiate()
jl.seval('using MyPySR, Optim, LineSearches')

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

        # ensure operators have sensible defaults if None
        if self.binary_operators is None:
            self.binary_operators = ["+", "*", "/", "-"]
        if self.unary_operators is None:
            self.unary_operators = ["cos", "exp"]

        # store any additional keys for later forwarding to Julia
        self.kwargs = kwargs

        # placeholders for attributes that are set during fit
        self.hall_of_fame_ = None
        self.equations_ = None
        self.options_ = None
        self.best_idx_ = None

    def fit(self, X, y, weights=None, variable_names=None):
        # defer heavy imports until they are actually needed
        

        if self.random_state is not None:
            jl.Random.seed_b(self.random_state)

        # Handle operators - they can be either symbols (e.g., "+") or custom functions (e.g., "f(x,y) = ...")
        bin_ops_code_parts = []
        for op in self.binary_operators:
            if "(" in op and "=" in op:
                # Custom function definition - store in Julia and reference by name
                func_name = op.split("(")[0].strip()
                jl.seval(f"__pySR_bin_op_{len(bin_ops_code_parts)} = {op}")
                bin_ops_code_parts.append(f"Main.__pySR_bin_op_{len(bin_ops_code_parts)}")
            else:
                # Simple operator symbol - map to Julia function
                op_map = {
                    "+": "+",
                    "*": "*",
                    "/": "/",
                    "-": "-",
                    "^": "safe_pow",
                    ">": "greater",
                    "<": "less",
                    ">=": "greater_equal",
                    "<=": "less_equal",
                }
                jl_func = op_map.get(op, op)  # fallback to the op itself if not in map
                bin_ops_code_parts.append(jl_func)
        bin_ops_code = "[" + ", ".join(bin_ops_code_parts) + "]"

        una_ops_code_parts = []
        for op in self.unary_operators:
            if "(" in op and "=" in op:
                # Custom function definition
                jl.seval(f"__pySR_una_op_{len(una_ops_code_parts)} = {op}")
                una_ops_code_parts.append(f"Main.__pySR_una_op_{len(una_ops_code_parts)}")
            else:
                # Simple operator symbol - map to Julia function
                op_map = {
                    "sin": "sin",
                    "cos": "cos",
                    "exp": "exp",
                    "log": "safe_log",
                    "log10": "safe_log10",
                    "log2": "safe_log2",
                    "sqrt": "safe_sqrt",
                    "abs": "abs",
                    "tan": "tan",
                    "tanh": "tanh",
                    "sinh": "sinh",
                    "cosh": "cosh",
                    "asin": "safe_asin",
                    "acos": "safe_acos",
                    "atan": "atan",
                }
                jl_func = op_map.get(op, op)  # fallback to the op itself if not in map
                una_ops_code_parts.append(jl_func)
        una_ops_code = "[" + ", ".join(una_ops_code_parts) + "]"

        mutation_weights = jl.MyPySR.MutationWeights(
            mutate_constant=self.weight_mutate_constant,
            mutate_operator=self.weight_mutate_operator,
            add_node=self.weight_add_node,
            insert_node=self.weight_insert_node,
            delete_node=self.weight_delete_node,
            simplify=self.weight_simplify,
            randomize=self.weight_randomize,
            do_nothing=self.weight_do_nothing,
        )

        # Create Options in Julia by constructing a string to strictly enforce types
        def to_jl(val):
            if isinstance(val, bool):
                return "true" if val else "false"
            if val is None:
                return "nothing"
            if isinstance(val, str):
                if val.startswith(":") or val in ["nothing", "true", "false"]:
                    return val
                # Check if it looks like a code/function definition (contains 'function' or ends with 'end')
                if "function" in val or val.strip().endswith("end") or "=" in val and "\n" in val:
                    # Store in Julia and return reference
                    var_name = f"__pySR_code_{id(val)}"
                    jl.seval(f"{var_name} = {val}")
                    return f"Main.{var_name}"
                return f'"{val}"'
            return str(val)

        def to_f32(val):
            if val is None:
                return "nothing"
            return f"Float32({val})"

        # Handle constraints
        def format_constraints(constraints):
            if constraints is None:
                return "nothing"
            items = []
            for op, val in constraints.items():
                if isinstance(val, tuple):
                    items.append(f'"{op}" => ({val[0]}, {val[1]})')
                else:
                    items.append(f'"{op}" => {val}')
            return "[" + ", ".join(items) + "]"

        # Handle complexity mapping
        def format_complexity(complexity):
            if complexity is None:
                return "nothing"
            if isinstance(complexity, dict):
                items = [f'"{op}" => {val}' for op, val in complexity.items()]
                return "[" + ", ".join(items) + "]"
            return str(complexity)

        # Handle optimizer options
        def format_optimizer_options(options):
            if options is None:
                return "nothing"
            items = []
            for k, v in options.items():
                items.append(f"{k} = {to_jl(v)}")
            return "(; " + ", ".join(items) + ")"

        # Handle optimizer algorithm and linesearch
        def format_optimizer_algorithm(algo, linesearch):
            ls_map = {
                "hagerzhang": "LineSearches.HagerZhang()",
                "backtracking": "LineSearches.BackTracking()",
                "morethuente": "LineSearches.MoreThuente()",
                "strongwolfe": "LineSearches.StrongWolfe()",
            }
            ls_str = ls_map.get(linesearch, "LineSearches.BackTracking()")
            if algo == "BFGS":
                return f"Optim.BFGS(; linesearch={ls_str})"
            else:
                return "Optim.NelderMead()"

        # build a string with any extra keyword arguments provided by the user
        extra_str = ""
        if self.kwargs:
            parts = []
            for k, v in self.kwargs.items():
                parts.append(f"{k}={to_jl(v)}")
            extra_str = ",\n            " + ",\n            ".join(parts)

        options_str = f"""
        MyPySR.Options(
            binary_operators={bin_ops_code},
            unary_operators={una_ops_code},
            maxsize={int(self.maxsize)},
            maxdepth={to_jl(self.maxdepth)},
            populations={int(self.populations)},
            population_size={int(self.population_size)},
            ncycles_per_iteration={int(self.ncycles_per_iteration)},
            alpha={to_f32(self.alpha)},
            annealing={to_jl(self.annealing)},
            batching={to_jl(self.batching)},
            batch_size={int(self.batch_size)},
            verbosity={to_jl(self.verbosity)},
            parsimony={to_f32(self.parsimony)},
            adaptive_parsimony_scaling={float(self.adaptive_parsimony_scaling)},
            variable_prune_start={int(self.variable_prune_start)},
            variable_prune_ramp={int(self.variable_prune_ramp)},
            variable_prune_max={to_f32(self.variable_prune_max)},
            tournament_selection_n={int(self.tournament_selection_n)},
            tournament_selection_p={to_f32(self.tournament_selection_p)},
            crossover_probability={to_f32(self.crossover_probability)},
            perturbation_factor={to_f32(self.perturbation_factor)},
            mutation_weights=Main.set_pySR_mutation_weights,
            constraints={format_constraints(self.constraints)},
            nested_constraints={to_jl(self.nested_constraints)},
            elementwise_loss={self.elementwise_loss if self.elementwise_loss else "nothing"},
            loss_function={self.loss_function if self.loss_function else "nothing"},
            loss_function_expression={self.loss_function_expression if self.loss_function_expression else "nothing"},
            loss_scale=:{self.loss_scale},
            complexity_of_operators={format_complexity(self.complexity_of_operators)},
            complexity_of_constants={to_jl(self.complexity_of_constants)},
            complexity_of_variables={to_jl(self.complexity_of_variables)},
            dimensional_constraint_penalty={to_f32(self.dimensional_constraint_penalty)},
            dimensionless_constants_only={to_jl(self.dimensionless_constants_only)},
            use_frequency={to_jl(self.use_frequency)},
            use_frequency_in_tournament={to_jl(self.use_frequency_in_tournament)},
            fraction_replaced={to_f32(self.fraction_replaced)},
            fraction_replaced_hof={to_f32(self.fraction_replaced_hof)},
            topn={int(self.topn)},
            should_simplify={to_jl(self.should_simplify)},
            should_optimize_constants={to_jl(self.should_optimize_constants)},
            optimizer_algorithm={format_optimizer_algorithm(self.optimizer_algorithm, self.optimizer_linesearch)},
            optimizer_nrestarts={int(self.optimizer_nrestarts)},
            optimizer_probability={to_f32(self.optimize_probability)},
            optimizer_iterations={int(self.optimizer_iterations)},
            optimizer_f_calls_limit={to_jl(self.optimizer_f_calls_limit)},
            optimizer_options={format_optimizer_options(self.optimizer_options)},
            probability_negate_constant={to_f32(self.probability_negate_constant)},
            migration={to_jl(self.migration)},
            hof_migration={to_jl(self.hof_migration)},
            skip_mutation_failures={to_jl(self.skip_mutation_failures)},
            deterministic={to_jl(self.deterministic)},
            timeout_in_seconds={to_jl(self.timeout_in_seconds)},
            max_evals={to_jl(self.max_evals)},
            progress={to_jl(self.progress)},
            print_precision={int(self.print_precision)},
            output_directory={to_jl(self.output_directory)}{extra_str},
        )
        """
        # Store mutation_weights in Julia global first
        jl.set_pySR_mutation_weights = mutation_weights
        self.options_ = jl.seval(options_str)

        # Convert X, y to Julia arrays
        X_jl = np.ascontiguousarray(X).T # Julia expects (n_features, n_samples)
        y_jl = np.ascontiguousarray(y)

        # Handle parallelism
        parallelism_jl = self.parallelism
        if parallelism_jl is None:
            parallelism_jl = ":multithreading"
        elif parallelism_jl == "serial":
            parallelism_jl = ":serial"
        elif parallelism_jl == "multithreading":
            parallelism_jl = ":multithreading"
        elif parallelism_jl == "multiprocessing":
            parallelism_jl = ":multiprocessing"
        
        if isinstance(parallelism_jl, str) and parallelism_jl.startswith(":"):
            parallelism_jl = jl.seval(parallelism_jl)

        # Call equation_search
        self.hall_of_fame_ = jl.MyPySR.equation_search(
            X_jl, y_jl,
            niterations=self.niterations,
            options=self.options_,
            parallelism=parallelism_jl,
            variable_names=variable_names,
        )

        self._process_results()
        return self

    def _process_results(self):
        # Extract results from hall_of_fame
        # defer heavy imports until they are actually needed
        import numpy as np
        import pandas as pd
        dominating = jl.MyPySR.calculate_pareto_frontier(self.hall_of_fame_)
        
        results = []
        for member in dominating:
            complexity = jl.MyPySR.compute_complexity(member, self.options_)
            loss = member.loss
            score = 0.0 # Placeholder for score
            equation = jl.MyPySR.string_tree(member.tree, self.options_)
            results.append({
                "complexity": complexity,
                "loss": loss,
                "score": score,
                "equation": equation,
                "member": member # Keep reference to Julia object
            })
        
        self.equations_ = pd.DataFrame(results)

        # Calculate score (e.g., -d(log loss)/d(complexity))
        if len(self.equations_) > 1:
            for i in range(1, len(self.equations_)):
                delta_c = self.equations_.loc[i, "complexity"] - self.equations_.loc[i-1, "complexity"]
                if delta_c > 0:
                    loss_i = self.equations_.loc[i, "loss"]
                    loss_prev = self.equations_.loc[i-1, "loss"]
                    # Avoid log(0)
                    eps = 1e-10
                    score = -(np.log(loss_i + eps) - np.log(loss_prev + eps)) / delta_c
                    self.equations_.loc[i, "score"] = score

        # Determine best index based on model_selection
        if self.model_selection == "best":
            # Typically "best" is highest score, but we should have a default
            self.best_idx_ = self.equations_["score"].idxmax()
        elif self.model_selection == "accuracy":
            # Lowest loss
            self.best_idx_ = self.equations_["loss"].idxmin()
        elif self.model_selection == "score":
            self.best_idx_ = self.equations_["score"].idxmax()
        else:
            self.best_idx_ = len(self.equations_) - 1

    def predict(self, X):
        if self.equations_ is None:
            raise ValueError("Regressor has not been fitted yet.")
        
        best_member = self.equations_.loc[self.best_idx_]["member"]
        
        X_jl = np.ascontiguousarray(X).T
        output, did_succeed = jl.MyPySR.eval_tree_array(best_member.tree, X_jl, self.options_)
        
        return np.array(output)

    def get_best_equation(self):
        if self.equations_ is None:
            return None
        return self.equations_.loc[self.best_idx_]["equation"]
