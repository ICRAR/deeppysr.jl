import numpy as np
from deeppysr import PySRRegressor

def test_multitarget():
    # Create a simple multi-target dataset
    X = np.random.randn(100, 2)
    y1 = 2 * X[:, 0] + 3 * X[:, 1]
    y2 = X[:, 0] * X[:, 1]
    y = np.stack([y1, y2], axis=1)

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    model = PySRRegressor(
        niterations=5,
        populations=3,
        population_size=10,
        binary_operators=["+", "*"],
        unary_operators=["cos"],
        model_selection="best",
        verbosity=1,
    )

    print("Fitting model...")
    model.fit(X, y)

    print("\nEquations:")
    print(model.equations_)
    
    print("\nBest equations:")
    print(model.get_best_equation())

    print("\nSympy:")
    print(model.sympy())

    print("\nPredicting...")
    y_pred = model.predict(X)
    print(f"y_pred shape: {y_pred.shape}")
    
    assert y_pred.shape == y.shape
    print("Multi-target test passed!")

if __name__ == "__main__":
    test_multitarget()
