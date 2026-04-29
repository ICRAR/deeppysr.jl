### Detailed Core Algorithm Differences: `DeepPySR.jl` vs. `SymbolicRegression.jl`

`DeepPySR.jl` introduces several specific modifications to the core evolutionary algorithm used in `SymbolicRegression.jl`. These changes primarily focus on **automated feature selection (pruning)** and **population diversity control (adaptive parsimony)**.

#### 1. Dynamic Variable Pruning Schedule
While both packages support variable mutation, `DeepPySR.jl` implements a sophisticated scheduling mechanism for feature reduction:
- **How it works**: The algorithm tracks the current iteration number and dynamically scales the probability of the `prune_variable` mutation.
- **Parameters**:
    - `variable_prune_start`: A delay before pruning begins.
    - `variable_prune_ramp`: A linear ramp-up period for the pruning pressure.
    - `variable_prune_max`: The maximum weight for pruning relative to other mutations.
- **Goal**: This allows the search to begin by exploring high-complexity equations involving many input features and then "squeeze" out the less relevant ones as the search matures, effectively performing automated feature selection.

#### 2. Adaptive Parsimony Scaling (Tournament Selection)
In the standard algorithm, parsimony is often a fixed penalty based on equation size. `DeepPySR.jl` adds an **adaptive** layer to tournament selection:
- **Frequency Punishment**: It tracks how often each equation size (number of nodes) appears in the current population.
- **The Formula**: During tournament selection, the cost of an individual is adjusted:
  `adjusted_cost = original_cost * exp(adaptive_parsimony_scaling * frequency)`
- **Algorithmic Impact**: If equations of size 10 are dominating the population, they are penalized more heavily. This forces the search to explore under-represented complexities, preventing the population from getting stuck in a "local complexity optimum" (bloat or premature simplification).

#### 3. Initial Population Seeding (Additive Guess)
`DeepPySR.jl` modifies the initialization phase of the evolutionary search:
- **Feature Inclusion**: If variable pruning is enabled, the algorithm seeds the first member of a new population with an additive expression of all available features (e.g., `x1 + x2 + x3 ...`).
- **Logic**: This ensures that every variable is "seen" by the genetic algorithm at the start, providing a baseline for the pruning mechanism to act upon.

#### 4. Template-Aware Evolution
`DeepPySR.jl` has tighter integration with `TemplateExpression` from `DynamicExpressions.jl`:
- **Fixed Structures**: It allows the search to evolve sub-components of a fixed "template" (e.g., `a * f(x) + b * g(y)` where `f` and `g` are evolved but the outer structure is fixed).
- **Complexity Calculation**: The core complexity engine (`compute_complexity`) is specialized to handle these templates, allowing the user to assign different complexity weights to different parts of the template.

#### 5. Integration of Constant Optimization (`s_r_cycle`)
The "Single Regression Cycle" (`s_r_cycle`) in `DeepPySR.jl` is more tightly coupled with the `Optim.jl` backend for constant optimization:
- Every time a mutation produces a better equation structure, the algorithm has a specific `optimizer_probability` to immediately trigger a fine-grained optimization of its numeric constants.
- In `DeepPySR.jl`, this is often configured to run more frequently during the "warmup" phase to establish stable models before the pruning phase starts.

#### Summary Table
| Feature | SymbolicRegression.jl (Standard) | DeepPySR.jl (This Project) |
| :--- | :--- | :--- |
| **Feature Selection** | Manual or fixed weights | **Dynamic Pruning Schedule** (Start/Ramp/Max) |
| **Diversity Control** | Parsimony penalty | **Adaptive Frequency-based Punishment** |
| **Population Start** | Random trees | **Seeded with all features** (if pruning is on) |
| **Architecture** | Pure expression trees | **Template-based** or Graph-based evolution |
| **Python API** | External `PySR` package | **Internal `deeppysr`** (using `juliacall`) |