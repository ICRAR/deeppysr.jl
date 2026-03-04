import sys
import os
import numpy as np
# Add the python directory to sys.path so we can find pypysr
sys.path.append(os.path.join(os.getcwd(), "python"))
from pypysr import PySRRegressor

def main():
    # Create some data
    X = np.random.randn(100, 5).astype(np.float32)
    y = 2 * np.cos(X[:, 3]) + X[:, 0]**2 - 2

    # Initialize and fit the regressor
    regressor = PySRRegressor(
        niterations=5,  # Small number for quick test
        binary_operators=["+", "*", "/", "-"],
        unary_operators=["cos", "exp"],
        maxsize=20,
        verbosity=1
    )

    print("Fitting...")
    regressor.fit(X, y)

    print("\nEquations found:")
    print(regressor.equations_)

    print("\nBest equation:")
    print(regressor.get_best_equation())

    print("\nPredicting...")
    y_pred = regressor.predict(X)
    print(f"Predictions (first 5): {y_pred[:5]}")
    print(f"Actual (first 5): {y[:5]}")

    mse = np.mean((y - y_pred)**2)
    print(f"\nMSE: {mse}")

if __name__ == "__main__":
    main()
