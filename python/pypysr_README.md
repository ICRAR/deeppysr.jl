# pypysr Python Wrapper

This is a Python wrapper for MyPySR.jl.

## Installation

### Option 1: Install from the repository root

```bash
pip install -e .
```

## Usage

Once installed, use `pypysr`:

```python
from pypysr import PySRRegressor
import numpy as np

X = np.random.randn(100, 5).astype(np.float32)
y = 2*np.cos(X[:,3]) + X[:,0]**2 - 2

model = PySRRegressor(
    niterations=10,
    binary_operators=["+","*","/", "-"],
    unary_operators=["sin","cos","exp","log"],
)

model.fit(X, y)
print(model.equations_)
```

## Notes

- The package maintains its own independent Julia environment in `python/pypysr/julia_src`.

## Support

For issues, check:
- The MyPySR.jl repository
- The original `pypysr` documentation for general usage patterns
