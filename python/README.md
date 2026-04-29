# deeppysr Python wrapper

This wrapper exposes a familiar interface for the DeepPySR.jl symbolic regression engine. It supports both standard symbolic regression (`PySRRegressor`) and multi-layer symbolic regression (`DeepPySR`).

## Installation

```bash
pip install -e .
```

## Basic usage (PySRRegressor)

```python
from deeppysr import PySRRegressor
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

### Multi-layer Symbolic Regression (DeepPySR)

`DeepPySR` allows for stacking multiple layers of symbolic regression to find more complex, hierarchical relationships.

```python
from deeppysr import DeepPySR
import numpy as np

X = np.random.randn(100, 5)
y = np.cos(X[:, 0]) + X[:, 1]**2

# Initialize DeepPySR with 2 layers
model = DeepPySR(
    max_layers=2,
    niterations=10,
    binary_operators=["+", "*"],
    unary_operators=["cos", "exp"],
)

model.fit(X, y)
print(model.sympy()) # View the discovered multi-layer expressions

### Tuning Accuracy vs. Simplicity

`DeepPySR` supports two parameters to balance accuracy and complexity:
- `pareto_r2_weight`: Weight given to the $R^2$ score (higher means more focus on accuracy).
- `pareto_lambda`: Penalty for equation complexity (higher means more focus on simplicity).

```python
model = DeepPySR(
    max_layers=2,
    pareto_r2_weight=5.0,
    pareto_lambda=0.005
)
```

# Visualize the hierarchy
model.plot("hierarchy.png")
model.plot_circle("circle.png")
```

## Demos

Check out the `demo/` directory for advanced use cases:

- **`demo_usage.py`**: A complete example showing how `DeepPySR` can recover a 4-layer symbolic hierarchy from a synthetic dataset with 15 variables.
- **`category_demo.py`**: Shows how to use categorical variables and custom conditional operators (e.g., `Piecewise`) within the symbolic search.

## Advanced Configuration

The constructor for both `PySRRegressor` and `DeepPySR` accepts any keyword arguments supported by the Julia `DeepPySR.Options` struct. You can also pass a dictionary of parameters:

```python
params = {
    "niterations": 50,
    "maxsize": 25,
    "binary_operators": ["+", "*"],
}
model = PySRRegressor(**params)
```

### Custom expression specs

```python
from deeppysr import TemplateExpressionSpec, TemplateStructure

struct = TemplateStructure()  # build an empty/default structure
spec = TemplateExpressionSpec(structure=struct)
model = PySRRegressor(expression_spec=spec)
```

See `python/example.py` for more examples.
