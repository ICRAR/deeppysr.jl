import numpy as np
import pandas as pd
from deeppysr import DeepPySR
import sympy as sp

def test_extra_constants_injection():
    """Test that constants are correctly injected into the regressor's operators."""
    params = {
        "extra_constants": ["pi", "speed_of_light", "planck_constant"],
    }
    # DeepPySR passes params to internal PySRRegressor
    model = DeepPySR(**params)
    
    # We can't easily check internal PySRRegressor before fit without some hacking
    # but we can check if they are in the params
    assert model.extra_constants == ["pi", "speed_of_light", "planck_constant"]

def test_deep_pysr_fit_with_constant():
    """Test that DeepPySR can fit a constant symbolic expression."""
    X = np.random.uniform(-1, 1, (100, 1)).astype(np.float32)
    # y = pi * x
    y = np.pi * X[:, 0]
    
    params = {
        "extra_constants": ["pi"],
        "binary_operators": ["*"],
        "unary_operators": [], 
        "niterations": 100,
        "populations": 20,
        "population_size": 50,
        "max_layers": 1,
        "verbosity": 0,
        "random_state": 42,
        "complexity_of_constants": 2, # pi(x) will have complexity 1, float will have 2
    }
    
    regressor = DeepPySR(**params)
    regressor.fit(X, y)
    
    sympy_eq = regressor.sympy()
    print(f"DeepPySR Sympy equation: {sympy_eq}")
    y_pred = regressor.predict(X)
    # Check if 'pi' is in the sympy output
    assert "pi" in str(sympy_eq)

if __name__ == "__main__":
    test_extra_constants_injection()
    test_deep_pysr_fit_with_constant()
    print("All tests passed!")
