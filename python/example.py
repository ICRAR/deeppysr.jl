import sys
import os
import numpy as np
from deeppysr import PySRRegressor

def main():
    # Create some data
    X = np.random.randn(100, 5).astype(np.float32)
    y = 2 * np.cos(X[:, 3]) + X[:, 0]**2 - 2

    # Initialize using a dictionary of keyword arguments (original PySR style)
    params = {
        "model_selection": "best",
        "niterations": 10,
        "binary_operators": ["+", "*", "/", "-"],
        "unary_operators": ["sin", "cos", "exp", "log"],
        "maxsize": 20,
        "population_size": 33,
        "populations": 15,
        "ncycles_per_iteration": 550,
        "should_optimize_constants": False,
        "precision": 32,
        "verbosity": 1,
    }
    regressor = PySRRegressor(**params)

    print("Fitting...")
    regressor.fit(X, y)

    print("\nEquations found:")
    print(regressor.equations_)

    print("\nBest equation:")
    print(regressor.get_best_equation())

    print("\nPredicting...")
    y_pred = regressor.predict(X)
    print(f"MSE: {np.mean((y - y_pred)**2)}")

if __name__ == "__main__":
    main()
