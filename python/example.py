import sys
import os
import numpy as np
from deeppysr import PySRRegressor, DeepPySR

def main():
    # Create some data
    X = np.random.randn(100, 5).astype(np.float32)
    y = 2 * np.cos(X[:, 3]) + X[:, 0]**2 - 2

    print("--- PySRRegressor Example (Internal) ---")
    # Initialize PySRRegressor from this project
    params = {
        "niterations": 5,
        "binary_operators": ["+", "*", "/", "-"],
        "unary_operators": ["sin", "cos", "exp", "log"],
        "maxsize": 20,
        "verbosity": 0,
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
