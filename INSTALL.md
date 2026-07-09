# DeepPySR — Installation Guide

## Prerequisites

| Requirement | Minimum version | Notes |
|-------------|----------------|-------|
| Python | 3.9 | 3.10+ recommended |
| Julia | 1.9 | Installed automatically via `juliacall` if absent |
| pip | 23+ | `pip install --upgrade pip` |

---

## 1. Install Julia (required)

`deeppysr` calls Julia under the hood via `juliacall`.  Julia is **not** installed
automatically by pip, so you must install it first.

### Option A — Official installer (recommended)

```bash
curl -fsSL https://install.julialang.org | sh
```

Follow the prompts, then restart your terminal so that `julia` is on your `PATH`.

### Option B — juliaup (version manager)

```bash
# macOS / Linux
curl -fsSL https://install.julialang.org | sh -s -- --yes

# Windows (PowerShell)
winget install julia -s msstore
```

Verify:

```bash
julia --version   # should print e.g. julia version 1.11.x
```

---

## 2. Install deeppysr

### From PyPI (once published)

```bash
pip install deeppysr
```

### From source (development install)

```bash
git clone https://github.com/ICRAR/deeppysr.jl.git
cd deeppysr.jl
pip install -e .
```

The `-e` flag installs in editable mode so that local changes to the Python
source are picked up immediately without re-installing.

---

## 3. First-run setup

The very first time you `import deeppysr` (or call `.fit()`), the package will:

1. Activate a bundled Julia environment (`julia_src/`).
2. Download & compile Julia dependencies (this takes **3–10 minutes** on a cold
   machine; subsequent starts are fast thanks to Julia's precompilation cache).

You can trigger this step manually so it doesn't happen mid-experiment:

```python
import deeppysr  # triggers Julia startup and precompilation
```

Or from the command line:

```bash
python -c "import deeppysr"
```

---

## 4. Optional dependencies

Install these to unlock the example notebooks and visualisation features:

```bash
pip install matplotlib networkx scipy jupyter
```

| Package | Purpose |
|---------|---------|
| `matplotlib` | Plots inside notebooks |
| `networkx` | Relationship-graph visualisation (`DeepPySR.plot()`) |
| `scipy` | Feynman / bodyfat dataset loading helpers |
| `jupyter` | Running the example notebooks |

---

## 5. Verify your installation

```python
import numpy as np
from deeppysr import PySRRegressor

X = np.random.randn(50, 2).astype(np.float32)
y = X[:, 0] ** 2 + np.sin(X[:, 1])

model = PySRRegressor(niterations=5, verbosity=0)
model.fit(X, y)
print("Best equation:", model.equations_["sympy_format"].iloc[-1])
```

If this runs without error, you are good to go.

---

## 6. Troubleshooting

### `juliacall` cannot find Julia

Make sure `julia` is on your `PATH`:

```bash
which julia        # Linux / macOS
where julia        # Windows
```

If Julia was just installed, restart your terminal.

### Slow first import

Julia must compile dependencies on the first run.  This is normal and only
happens once per Julia version.  Subsequent imports start in a few seconds.

### `PackageSpec` / `Pkg` errors during precompilation

Your Julia depot may be stale.  Try:

```bash
julia -e 'using Pkg; Pkg.update()'
```

### Python version conflicts

Create a clean virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
.\.venv\Scripts\activate    # Windows
pip install deeppysr
```

---

## 7. Docker (optional)

A minimal `Dockerfile` for reproducible experiments:

```dockerfile
FROM python:3.11-slim

# Install Julia
RUN apt-get update && apt-get install -y curl && \
    curl -fsSL https://install.julialang.org | sh -s -- --yes && \
    apt-get clean

ENV PATH="/root/.juliaup/bin:$PATH"

WORKDIR /app
COPY . .
RUN pip install --no-cache-dir ".[examples]"

# Warm up Julia precompilation
RUN python -c "import deeppysr"
```

---

## 8. Updating

```bash
pip install --upgrade deeppysr
```

After a major update, it is a good idea to clear Julia's precompilation cache so
the new Julia sources are re-compiled:

```bash
julia -e 'using Pkg; Pkg.gc()'
```