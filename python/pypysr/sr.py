import numpy as np
import pandas as pd
from juliacall import Main as jl
import os

# Initialize Julia and load MyPySR
# We assume MyPySR.jl is in the parent directory of where this file is run or in the current directory.
# For simplicity, we'll try to add the project path.
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
jl.seval('using Pkg')
jl.Pkg.activate(project_path)
jl.seval('using MyPySR')

class PySRRegressor:
    def __init__(
        self,
        niterations=100,
        binary_operators=["+", "*", "/", "-"],
        unary_operators=["cos", "exp"],
        maxsize=20,
        populations=15,
        population_size=33,
        ncycles_per_iteration=550,
        alpha=0.1,
        annealing=False,
        batching=False,
        batch_size=50,
        parallelism=":multithreading",
        random_state=None,
        verbosity=1,
    ):
        self.niterations = niterations
        self.binary_operators = binary_operators
        self.unary_operators = unary_operators
        self.maxsize = maxsize
        self.populations = populations
        self.population_size = population_size
        self.ncycles_per_iteration = ncycles_per_iteration
        self.alpha = alpha
        self.annealing = annealing
        self.batching = batching
        self.batch_size = batch_size
        self.parallelism = parallelism
        self.random_state = random_state
        self.verbosity = verbosity

        self.hall_of_fame_ = None
        self.equations_ = None
        self.options_ = None

    def fit(self, X, y, weights=None, variable_names=None):
        if self.random_state is not None:
            jl.Random.seed_b(self.random_state)

        # Convert operators to Julia symbols/functions
        # This is a simplification; a real wrapper would need more robust mapping
        bin_ops = jl.seval("[" + ",".join(self.binary_operators) + "]")
        una_ops = jl.seval("[" + ",".join(self.unary_operators) + "]")

        self.options_ = jl.MyPySR.Options(
            binary_operators=bin_ops,
            unary_operators=una_ops,
            maxsize=self.maxsize,
            populations=self.populations,
            population_size=self.population_size,
            ncycles_per_iteration=self.ncycles_per_iteration,
            alpha=self.alpha,
            annealing=self.annealing,
            batching=self.batching,
            batch_size=self.batch_size,
            verbosity=self.verbosity,
        )

        # Convert X, y to Julia arrays (juliacall handles this mostly)
        X_jl = np.ascontiguousarray(X).T # Julia expects (n_features, n_samples)
        y_jl = np.ascontiguousarray(y)

        # Call equation_search
        self.hall_of_fame_ = jl.MyPySR.equation_search(
            X_jl, y_jl,
            niterations=self.niterations,
            options=self.options_,
            parallelism=jl.seval(self.parallelism) if isinstance(self.parallelism, str) and self.parallelism.startswith(":") else self.parallelism,
            variable_names=variable_names,
        )

        self._process_results()
        return self

    def _process_results(self):
        # Extract results from hall_of_fame
        dominating = jl.MyPySR.calculate_pareto_frontier(self.hall_of_fame_)
        
        results = []
        for member in dominating:
            complexity = jl.MyPySR.compute_complexity(member, self.options_)
            loss = member.loss
            equation = jl.MyPySR.string_tree(member.tree, self.options_)
            results.append({
                "complexity": complexity,
                "loss": loss,
                "equation": equation,
                "member": member # Keep reference to Julia object
            })
        
        self.equations_ = pd.DataFrame(results)

    def predict(self, X):
        if self.equations_ is None:
            raise ValueError("Regressor has not been fitted yet.")
        
        # Use the best equation (last one in Pareto frontier)
        best_member = self.equations_.iloc[-1]["member"]
        
        X_jl = np.ascontiguousarray(X).T
        output, did_succeed = jl.MyPySR.eval_tree_array(best_member.tree, X_jl, self.options_)
        
        return np.array(output)

    def get_best_equation(self):
        if self.equations_ is None:
            return None
        return self.equations_.iloc[-1]["equation"]
