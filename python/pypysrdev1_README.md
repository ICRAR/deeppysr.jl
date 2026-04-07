# pypysrdev1 Python Wrapper

This is a Python wrapper for the **dev1 branch** of MyPySR.jl. It is designed to work independently from the stable `pypysr` package, allowing you to test development features without affecting production code.

## Key Differences from pypysr

- **Package Name**: `pypysrdev1` (does not conflict with `pypysr`)
- **Branch**: Uses the dev1 branch of MyPySR.jl
- **Installation**: Can be installed alongside `pypysr` in the same Python environment

## Installation

### Option 1: Install from the repository root with dev1 config

```bash
pip install -e . --config-settings=@pyproject_dev1.toml
```

Or more explicitly, specify the pyproject file when building:

```bash
pip install -e . --config-settings=build-backend=setuptools.build_meta
```

Note: Modern pip may require you to explicitly use a different config. An alternative approach is:

```bash
cd /path/to/mypysr.jl
pip install setuptools>=61.0 wheel
python -m build --wheel -C=@pyproject_dev1.toml
```

### Option 2: Install with environment variable override

```bash
cd /path/to/mypysr.jl
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 pip install -e .
```

However, the most straightforward approach is to temporarily copy `pyproject_dev1.toml` to `pyproject.toml` when installing the dev1 version, or use pip's ability to specify a different config file directly.

### Option 3: Use a temporary pyproject.toml (Recommended)

```bash
cd /path/to/mypysr.jl
cp pyproject_dev1.toml pyproject.toml.bak
cp pyproject_dev1.toml pyproject.toml
pip install -e .
mv pyproject.toml.bak pyproject.toml
```

## Usage

Once installed, use `pypysrdev1` exactly like `pypysr`:

```python
from pypysrdev1 import PySRRegressor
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

## Installing Both pypysr and pypysrdev1

You can install both packages in the same Python environment:

```bash
# Install the stable version
pip install -e /path/to/mypysr.jl

# Install the dev1 version (use one of the methods above)
pip install -e /path/to/mypysr.jl --config-settings=...
```

Each package is completely independent with its own Julia environment, so they won't interfere with each other.

## Switching Between Versions

In the same Python script or project:

```python
# Use stable version
from pypysr import PySRRegressor as StablePySR

# Use development version
from pypysrdev1 import PySRRegressor as DevPySR

# Use both for comparison
stable_model = StablePySR(...)
dev_model = DevPySR(...)
```

## Notes

- Each package maintains its own independent Julia environment (in `python/pypysr/julia_src` and `python/pypysrdev1/julia_src`)
- The dev1 version uses the dev1 branch of MyPySR.jl for enhanced features or bug fixes
- Both packages can coexist without conflicts due to separate package names and Julia environments

## Support

For issues with the dev1 wrapper, check:
- Branch-specific changes in the dev1 branch of the MyPySR.jl repository
- The original `pypysr` documentation for general usage patterns
