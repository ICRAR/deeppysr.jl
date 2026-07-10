# DeepPySR — Example Notebooks

These Jupyter notebooks showcase `deeppysr` across a range of tasks.
Each notebook compares DeepPySR against conventional ML models and reports
R², RMSE, MAE (regression) or Accuracy, F1 (classification), alongside the
discovered symbolic formula.

## Notebooks

| Notebook | Description |
|----------|-------------|
| [`01_feynman_tests.ipynb`](01_feynman_tests.ipynb) | Recover Feynman physics equations (Coulomb's law, relativistic momentum, Boltzmann atmosphere) from noisy data |
| [`02_bodyfat_dataset.ipynb`](02_bodyfat_dataset.ipynb) | Predict body fat percentage; compare against Linear, Ridge, Lasso, Random Forest, Gradient Boosting |
| [`03_classification_tests.ipynb`](03_classification_tests.ipynb) | Symbolic classification on Iris, Breast Cancer, and Two Moons datasets |
| [`04_synthetic_variable_dependency.ipynb`](04_synthetic_variable_dependency.ipynb) | Variable dependency discovery, white noise robustness, and two-layer `DeepPySR` |

## Running the notebooks

```bash
# Install deeppysr from source (from the repo root)
pip install -e .

# Install notebook dependencies
pip install matplotlib networkx scipy jupyter

# Launch
jupyter notebook
```

Then open any `.ipynb` file from the browser interface.

## First run note

The first import of `deeppysr` triggers Julia precompilation (3–10 min, one-time cost).
Subsequent runs start in a few seconds.