# pypysr Python wrapper

This minimal wrapper exposes a familiar interface for the MyPySR.jl
symbolic regression engine.  It mirrors the Julia `SRRegressor` type and
behaves like the original [PySR](https://github.com/MilesCranmer/PySR)
wrapper.

## Basic usage

```python
from pypysr import PySRRegressor
import numpy as np

X = np.random.randn(100, 5).astype(np.float32)
y = 2*np.cos(X[:,3]) + X[:,0]**2 - 2

# you can either supply named parameters *or* a single dictionary
params = {
    "niterations": 10,
    "binary_operators": ["+","*","/", "-"],
    "unary_operators": ["sin","cos","exp","log"],
}

model = PySRRegressor(**params)        # original PySR style
# (or equivalently) model = PySRRegressor(niterations=10, **other_kwargs)

# custom expression specs
from pypysr import TemplateExpressionSpec, TemplateStructure

# template structure and spec can be constructed in Python and passed through
struct = TemplateStructure()  # build an empty/default structure
spec = TemplateExpressionSpec(structure=struct)
model = PySRRegressor(expression_spec=spec)

model.fit(X, y)
print(model.equations_)
```

The constructor accepts any keyword arguments supported by the Julia
`MyPySR.Options` struct; unknown keys are forwarded automatically.  You may
also supply a dictionary as the sole positional argument:

```python
model = PySRRegressor({"niterations": 50, "maxsize": 25})
```

See `python/example.py` for a runnable demonstration.
