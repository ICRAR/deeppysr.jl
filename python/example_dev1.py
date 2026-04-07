#!/usr/bin/env python3
"""
Example usage of pypysrdev1 - the development branch wrapper for MyPySR.jl

This example demonstrates the same functionality as the stable pypysr,
but using the dev1 branch of MyPySR.jl.

You can install pypysrdev1 by using pyproject_dev1.toml:
    pip install -e . --config-settings=@pyproject_dev1.toml
"""

import numpy as np
from pypysrdev1 import PySRRegressor

# Generate synthetic data
np.random.seed(42)
X = np.random.randn(100, 5).astype(np.float32)
y = (2 * np.cos(X[:, 3]) + X[:, 0] ** 2 - 2).astype(np.float32)

# Create and configure the regressor
model = PySRRegressor(
    niterations=5,  # Number of iterations
    binary_operators=["+", "*", "/", "-"],
    unary_operators=["sin", "cos", "exp", "log"],
    maxsize=25,
    verbosity=1,
    progress=True,
)

# Fit the model
print("Training symbolic regression model...")
model.fit(X, y)

# Display results
print("\n" + "=" * 60)
print("SYMBOLIC REGRESSION RESULTS (dev1)")
print("=" * 60)
if model.equations_ is not None:
    print(model.equations_)
    print(f"\nBest equation: {model.get_best_equation()}")
else:
    print("No equations found. Try increasing niterations.")

# Make predictions with the best model
if model.equations_ is not None:
    y_pred = model.predict(X)
    mse = np.mean((y - y_pred) ** 2)
    print(f"\nMean Squared Error on training data: {mse:.6f}")
