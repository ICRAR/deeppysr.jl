import sys
import os
import numpy as np
import sympy
import multiprocessing
from deeppysr import PySRRegressor, DeepPySR

def main():
    # Create some data
    X = np.random.randn(100, 5).astype(np.float32)
    y = 2 * np.cos(X[:, 3]) + X[:, 0]**2 - 2

    print("--- PySRRegressor Example (Internal) ---")
    # Initialize PySRRegressor from this project
    
    os_cpu_count = multiprocessing.cpu_count()
    sympy_cond = lambda x, y: sympy.Piecewise((y, x > 0), (0, True))
    
    # In PySR 1.x, parallelism='multiprocessing' with procs > 0 is standard for multi-core.
    # parallelism='multithreading' is for Julia-level threads and procs should be 0.
    # We'll use multithreading for better compatibility with PythonCall/Python objects on workers.
    parallelism = "multithreading" if os_cpu_count > 1 else "serial"
    
    # Use a more conservative default for procs to avoid memory exhaustion (Distributed.ProcessExitedException)
    # 4 workers is usually plenty for most symbolic regression tasks without excessive RAM overhead.
    # For multithreading, procs should be 0 as it uses Julia threads instead.
    default_procs = 0 if parallelism == "multithreading" else 0
    
    params = {
        "parallelism": parallelism,
        "maxsize": 40,
        "binary_operators": ["+", "*", "/", "-", "cond"],
        "extra_sympy_mappings": {
            'cond': sympy_cond,
        },
        # "warm_start": True,
        "unary_operators": ["exp", "log", "sin", "sqrt"],
        "parsimony": 0.001,
        "populations": 100,
        "population_size": 200,
        "ncycles_per_iteration": 200,
        "verbosity": 1,
        "denoise": False, # Denoising can be very slow or get stuck, disabled for stability
        "turbo": False, # Disabled to avoid LoopVectorization warnings that clutter output
        "procs": default_procs,
        "niterations": 100,#100,
        "timeout_in_seconds": 3000, # 10 minute timeout per fit to prevent hanging
    }
    regressor = PySRRegressor(**params)

    print("Fitting PySRRegressor...")
    regressor.fit(X, y)

    print("\nBest equation (PySRRegressor):")
    print(regressor.get_best_equation())

    print("\n--- DeepPySR Example ---")
    # Initialize DeepPySR
    deep_regressor = DeepPySR(
        max_layers=2,
        niterations=5,
        binary_operators=["+", "*"],
        unary_operators=["sin", "cos"],
        verbosity=0,
    )

    print("Fitting DeepPySR...")
    deep_regressor.fit(X, y)

    print("\nSympy representation (DeepPySR):")
    print(deep_regressor.sympy())

    print("\nPredicting with DeepPySR...")
    y_pred = deep_regressor.predict(X)
    print(f"DeepPySR MSE: {np.mean((y - y_pred)**2)}")

if __name__ == "__main__":
    main()
