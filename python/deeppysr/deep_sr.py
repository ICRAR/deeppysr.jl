import os, sys
import csv
import json
import warnings
import importlib
import inspect
import pandas as pd
import numpy as np
import sympy as sp

# Patch SymPy's imageset handler to fix KeyError: b_ in older SymPy versions
# See: https://github.com/sympy/sympy/issues/25330
try:
    import sympy.sets.handlers.functions as sshf
    from sympy import Lambda, S, Wild, Float, Dummy
    
    # Identify the specific handler for (Lambda, Integers)
    # This might vary depending on SymPy version's multipledispatch setup
    _handler = sshf._set_function.dispatch(Lambda, S.Integers.__class__)
    
    if _handler:
        _old_handler = _handler
        def _patched_handler(f, x):
            try:
                return _old_handler(f, x)
            except KeyError as e:
                # In some SymPy versions (like 1.12), the handler for (Lambda, Integers)
                # fails with KeyError: b_ when b_ is missing from the match dict.
                if str(e).strip("'") in ('b', 'b_'):
                    expr = f.expr
                    n = f.variables[0]
                    a_ = Wild('a', exclude=[n])
                    b_ = Wild('b', exclude=[n])
                    match = expr.match(a_*n + b_)
                    if match:
                        val_a = match.get(a_)
                        val_b = match.get(b_, S.Zero)
                        if val_a and not val_a.atoms(Float) and not val_b.atoms(Float):
                            from sympy import ImageSet
                            return ImageSet(Lambda(n, a_*n + b_), x).xreplace(match)
                    raise
                raise
        
        # We need to re-register the patched handler. 
        # Since it's multipledispatch, we can just register it again.
        sshf._set_function.register(Lambda, S.Integers.__class__)(_patched_handler)
except Exception:
    pass

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score, f1_score
from .deep_utils import is_redundant, ensure_output_dir, plot_n_layer_graph, plot_circlize

class DeepPySR:
    def __init__(
        self,
        max_layers=1,
        output_dir="outputs/deepPySR",
        stopping_score = 2,
        deeppysr_path = None,
        pareto_lambda = 0.001,
        pareto_r2_weight = 1.0,
        batching = False,
        batch_size = 50,
        warm_start=True,
        extra_constants=None,
        extra_constants_tolerance=1e-2,
        **pysr_kwargs
    ):
        self.deeppysr_path = deeppysr_path or os.environ.get("DEEPPYSR_PATH")
        self.warm_start = warm_start
        self.extra_constants = extra_constants
        self.extra_constants_tolerance = extra_constants_tolerance
        self.pysr_kwargs = pysr_kwargs

        self.decimal = 2
        self.max_layers = max_layers
        self.output_dir = output_dir
        self.stopping_score = stopping_score
        self.pareto_lambda = pareto_lambda
        self.pareto_r2_weight = pareto_r2_weight
        self.batching = batching
        self.batch_size = batch_size
        self.relationships_ = []
        self.equations_ = None

        # Cached provider model for warm start reuse across repeated fit() calls
        self._warm_start_provider_model = None
        self._warm_start_provider_info = None

    def get_params(self, deep=True):
        params = {
            "max_layers": self.max_layers,
            "output_dir": self.output_dir,
            "decimal": self.decimal,
            "stopping_score": self.stopping_score,
            "deeppysr_path": self.deeppysr_path,
            "pareto_lambda": self.pareto_lambda,
            "pareto_r2_weight": self.pareto_r2_weight,
            "batching": self.batching,
            "batch_size": self.batch_size,
            "warm_start": self.warm_start,
            "extra_constants": self.extra_constants,
            "extra_constants_tolerance": self.extra_constants_tolerance,
        }
        params.update(self.pysr_kwargs)
        return params

    def predict(self, X, index=None):
        """
        Predict y from input X using the discovered symbolic hierarchy.
        
        Parameters
        ----------
        X : ndarray | pandas.DataFrame
            Input data of shape `(n_samples, n_features)`.
        index : int, optional
            If provided, use the equation at this index from `self.equations_` 
            to override the root target's relationship.
            
        Returns
        -------
        y_predicted : ndarray
            Values predicted by the symbolic hierarchy.
        """
        if not self.relationships_:
            raise ValueError("Model is not fitted yet.")

        if isinstance(X, pd.DataFrame):
            X_input = X.values.astype(np.float64)
        else:
            X_input = np.asarray(X).astype(np.float64)

        # Create a dictionary to store values of intermediate variables
        # Initialize with input features
        values = {f"x{i}": X_input[:, i] for i in range(X_input.shape[1])}

        # Also initialize with extra constants if provided
        if self.extra_constants:
            try:
                from .sr import PySRRegressor
                reg = PySRRegressor()
                const_map = reg._constant_map
            except ImportError:
                const_map = {}
            
            for const_name in self.extra_constants:
                clean_name = const_name.replace('-', '_')
                if clean_name in const_map:
                    # Broadcast constant to input shape
                    values[clean_name] = np.full(X_input.shape[0], const_map[clean_name])
        
        # Filter to only use formulas for layer 1 (predict the target)
        sorted_rels = [rel for rel in self.relationships_ if rel.get('layer') == 1]
        
        if not sorted_rels:
            raise ValueError("No layer 1 formulas found in relationships_.")

        # If there are multiple relationships for the same target (due to grid search),
        # select the best one based on R2 (regression) or F1 (classification).
        # We group by target and pick the best.
        best_rels = {}
        for rel in sorted_rels:
            target = rel['target']
            if target not in best_rels:
                best_rels[target] = rel
            else:
                current_best = best_rels[target]
                # Determine if it's classification for this target
                # We can use the presence of F1 or some other heuristic
                is_classification = rel.get('f1', 0) > 0 or current_best.get('f1', 0) > 0
                
                if is_classification:
                    if rel.get('f1', 0) > current_best.get('f1', 0):
                        best_rels[target] = rel
                else:
                    if rel.get('r2', -np.inf) > current_best.get('r2', -np.inf):
                        best_rels[target] = rel
        
        sorted_rels = list(best_rels.values())
        
        # If index is provided, we need to override the root target's relationship
        if index is not None and self.equations_ is not None:
            if index >= len(self.equations_):
                raise ValueError(f"Index {index} is out of bounds for equations_ (length {len(self.equations_)})")
            
            root_names = self.target_name_ if isinstance(self.target_name_, list) else [self.target_name_]
            
            # We assume for now that index override only works for single-output root
            # or it applies to all root outputs if they share the same equations_ structure
            # (which they currently don't fully in DeepPySR if they are separate fits)
            
            target_eq = self.equations_.iloc[index]
            target_sympy = target_eq["sympy_format"]
            if not hasattr(target_sympy, "xreplace"):
                target_sympy = sp.sympify(target_sympy)
            
            # We need to replace the root relationships in sorted_rels
            new_sorted_rels = []
            for rel in sorted_rels:
                if rel['target'] in root_names and rel['layer'] == 1:
                    new_rel = rel.copy()
                    new_rel['sympy'] = target_sympy
                    new_rel['formula'] = str(target_sympy)
                    new_rel['involved'] = sorted({str(s) for s in target_sympy.free_symbols})
                    new_sorted_rels.append(new_rel)
                else:
                    new_sorted_rels.append(rel)
            sorted_rels = new_sorted_rels

        # Prepare custom mappings for lambdify to avoid conflicts with numpy functions
        # e.g., 'cond' in PySR vs 'numpy.linalg.cond'
        extra_mappings = self.pysr_kwargs.get('extra_sympy_mappings', {})

        for rel in sorted_rels:
            target = rel['target']
            expr = rel['sympy']
            involved = rel['involved']
            
            # Prepare lambdified function for fast evaluation
            symbols = [sp.Symbol(str(s)) for s in involved]
            
            # Identify and replace custom functions in extra_mappings
            # We map custom functions to SymPy expressions first, before lambdifying.
            curr_expr = expr
            
            # Map of name to function/lambda for lambdify
            custom_funcs = {}
            for name, mapping in extra_mappings.items():
                if hasattr(mapping, '__call__'):
                    f_sym = sp.Function(name)
                    if curr_expr.has(f_sym):
                        # Try to replace calls to this function with the result of calling the mapping
                        # We use SymPy's replace method which can handle function replacements
                        def make_replacer(m, fs):
                            def replacement(*args):
                                try:
                                    res = m(*args)
                                    if isinstance(res, sp.Basic):
                                        return res
                                except Exception:
                                    pass
                                return fs(*args) # Fallback to original
                            return replacement
                        
                        # We call it twice to handle nested custom functions if any
                        curr_expr = curr_expr.replace(f_sym, make_replacer(mapping, f_sym))
                        
                        # If after replacement it still exists, it means mapping didn't handle it
                        # as a SymPy expression, so we pass it to lambdify directly.
                        if curr_expr.has(f_sym):
                            custom_funcs[name] = mapping
                else:
                    # Not a callable, likely a direct mapping string/dict for lambdify
                    custom_funcs[name] = mapping

            # A special case: SymPy's ITE (If-Then-Else) or Piecewise 
            # can't handle Piecewise in the condition. We use piecewise_fold
            # to lift nested Piecewise and merge them into a single top-level Piecewise.
            try:
                curr_expr = sp.piecewise_fold(curr_expr)
            except Exception:
                # Fallback if piecewise_fold fails for some reason
                pass

            # Actually, even after piecewise_fold, we might have ITE(piecewise, ...)
            # if piecewise_fold didn't resolve everything.
            def merge_ite_piecewise(e):
                if isinstance(e, sp.ITE) and isinstance(e.args[0], sp.Piecewise):
                    cond_piecewise = e.args[0]
                    true_val = e.args[1]
                    false_val = e.args[2]
                    
                    new_args = []
                    for val, cond in cond_piecewise.args:
                        # If cond is true, result is ITE(val, true_val, false_val)
                        new_val = sp.ITE(val, true_val, false_val)
                        new_args.append((new_val, cond))
                    return sp.Piecewise(*new_args)
                
                if hasattr(e, 'args') and e.args:
                    new_args = [merge_ite_piecewise(arg) for arg in e.args]
                    if new_args != list(e.args):
                        return e.func(*new_args)
                return e

            curr_expr = merge_ite_piecewise(curr_expr)

            # Ensure we use a safe select that handles non-boolean conditions in Piecewise
            def safe_select(condlist, choicelist, default=np.nan):
                safe_condlist = []
                for c in condlist:
                    if isinstance(c, np.ndarray) and c.dtype != bool:
                        try:
                            # Try to convert to boolean
                            safe_condlist.append(c.astype(bool))
                        except Exception:
                            # If conversion fails, keep original and let np.select handle it
                            safe_condlist.append(c)
                    else:
                        safe_condlist.append(c)
                return np.select(safe_condlist, choicelist, default=default)

            # We pass both extra_mappings (for direct function names) 
            # and a dictionary of custom_funcs (mappings) to modules.
            # We also ensure 'select' is mapped to our safe_select.
            modules = [custom_funcs, extra_mappings, {'select': safe_select}, 'numpy']
            
            # Handle ComplexInfinity (zoo) and Infinity (oo) which can cause KeyError in lambdify for some printers
            curr_expr = curr_expr.subs({sp.zoo: sp.nan, sp.oo: sp.oo}) 
            # Note: sp.oo is usually handled, but zoo is not. Replacing zoo with nan is safe.

            func = sp.lambdify(symbols, curr_expr, modules=modules)
            
            # Get values for involved symbols
            args = [values[s] for s in involved]
            
            # Compute and store
            with np.errstate(all='ignore'):
                res = func(*args)
            if isinstance(res, (int, float, np.number)):
                # If it's a scalar, broadcast it to the input shape
                res = np.full(X_input.shape[0], res)
            values[target] = res
            
        if isinstance(self.target_name_, list):
            # Return multi-output predictions as a 2D array
            preds = [values[t] for t in self.target_name_]
            res = np.column_stack(preds)
        else:
            res = values[self.target_name_]
            
        # Robustly handle NaNs and Infs
        return np.nan_to_num(res, nan=0.0, posinf=1e10, neginf=-1e10)

    def predict_proba(self, X, index=None):
        """
        Return the raw predictions clipped to [0, 1] to serve as probabilities.
        """
        preds = self.predict(X, index=index)
        return np.clip(preds, 0, 1)

    def _fit_provider(self, X, y, target_names):
        """Fits one or more targets using the internal PySRRegressor."""
        # y can be 1D or 2D (multi-target)
        if not isinstance(target_names, list):
            target_names = [target_names]
            y = y.reshape(-1, 1)

        params = self.get_params()
        
        # Determine variable names for this fit
        n_features = X.shape[1]
        v_names = [f"x{i+1}" for i in range(n_features)]

        # Remove deepPySR specific params before passing to PySRRegressor
        for p in [
            "max_layers", "output_dir", "decimal", "stopping_score", "relationships_", 
            "pareto_lambda", "pareto_r2_weight", "deeppysr_path",
            "variable_prune_max", "variable_prune_start", "variable_prune_ramp",
            "batching", "batch_size"
        ]:
            params.pop(p, None)
        
        # Remove any other non-PySR arguments that might have been passed via **pysr_kwargs
        # This prevents "Unknown keyword argument" errors in Julia Options constructor
        # if the user passed extra arguments to DeepPySR that it doesn't use.
        # We only keep keys that are known to be used by PySRRegressor.
        try:
            from .sr import PySRRegressor as _InternalReg
            known_pysr_args = set(_InternalReg._DEFAULTS.keys())
            # Also allow some common extras that are handled in .fit()
            known_pysr_args.update({"random_state", "output_directory"})
            
            # Filter params
            params = {k: v for k, v in params.items() if k in known_pysr_args or k == "extra_constants"}
        except Exception:
            pass

        # sorting [rows, targets] might be needed for some providers
        if X.shape[0] > 10000:
            if "batching" not in self.pysr_kwargs:
                params["batching"] = True
            if "batch_size" not in self.pysr_kwargs and self.batch_size == 50:
                 # If user didn't override batch_size, use 500 for large datasets
                params["batch_size"] = 500

        # Apply conservative defaults for stability if not provided
        if "procs" not in params:
            # Use at most 4 workers to avoid Distributed.ProcessExitedException (memory exhaustion)
            # Standard PySR 1.x default is often too aggressive for many-layered DeepPySR
            params["procs"] = min((os.cpu_count() or 2) - 1, 4)


        # Configure PySR to use our output_dir for its files
        # We use a subfolder for each target set to avoid collisions if running in parallel
        # though currently it's sequential.
        target_output_dir = os.path.join(self.output_dir, "pysr_outputs", "_".join(target_names[:3]) + (f"_{len(target_names)}" if len(target_names) > 3 else ""))
        os.makedirs(target_output_dir, exist_ok=True)
        
        params["output_directory"] = target_output_dir
        
        # Dynamically import internal PySRRegressor
        import sys
        try:
            from .sr import PySRRegressor
        except (ImportError, ValueError):
            from deeppysr import PySRRegressor

        use_cached_model = False
        # For deeppysr, warm start is handled internally by PySRRegressor via its
        # own _warm_state_ cache; we still cache the model object so that state
        # is preserved across DeepPySR fit() calls.
        if self.warm_start and self._warm_start_provider_model is not None:
            prev = self._warm_start_provider_info or {}
            current_info = {
                "target_names": tuple(target_names),
                "X_shape": X.shape,
                "variable_names": tuple(v_names),
            }
            if prev == current_info:
                use_cached_model = True

        if use_cached_model:
            model = self._warm_start_provider_model
            if params.get("verbosity", 0) > 0:
                print("[DeepPySR] Reusing underlying provider model for warm start.")
        else:
            model = PySRRegressor(**params)
            if self.warm_start:
                self._warm_start_provider_model = model
                self._warm_start_provider_info = {
                    "target_names": tuple(target_names),
                    "X_shape": X.shape,
                    "variable_names": tuple(v_names),
                }

        # Robustly handle y shape
        y_fit = np.array(y).astype(np.float64)
        if y_fit.ndim == 2:
            if y_fit.shape[1] == 1:
                y_fit = y_fit.ravel()
            else:
                # Multiple targets: they expect [rows, targets] from us.
                pass

        # Ensure X is [rows, features] for model.fit() as it is standard Scikit-Learn.
        X_fit = X
            
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            try:
                # Both standard pysr and our custom providers now support multi-target in a single fit
                model.fit(X_fit, y_fit, variable_names=v_names)
            except Exception as e:
                if "juliacall" in sys.modules:
                    print(f"\n[DeepPySR] Error during internal fit: {e}")
                raise e

        all_eqs = model.equations_
        if all_eqs is None or (isinstance(all_eqs, list) and len(all_eqs) == 0):
            raise ValueError(f"No equations found for targets {target_names}")

        # deeppysr might return a dictionary of dataframes for multi-target
        # but let's check for standard PySR list first
        if isinstance(all_eqs, dict):
            all_eqs = [all_eqs[i] for i in sorted(all_eqs.keys())]
        elif not isinstance(all_eqs, list):
            all_eqs = [all_eqs]

        # Prepare parameters for grid search
        r2w_list = self.pareto_r2_weight if isinstance(self.pareto_r2_weight, (list, np.ndarray)) else [self.pareto_r2_weight]
        lambda_list = self.pareto_lambda if isinstance(self.pareto_lambda, (list, np.ndarray)) else [self.pareto_lambda]

        multi_target_results = {}
        
        for t_idx, target_name in enumerate(target_names):
            eqs = all_eqs[t_idx]

            # Dictionary to cache predictions to avoid redundant model.predict calls
            prediction_cache = {}
            target_results = []

            # Extract current target y
            if y_fit.ndim == 1:
                cur_y_fit = y_fit
            else:
                cur_y_fit = y_fit[:, t_idx]

            for r2w in r2w_list:
                for lam in lambda_list:
                    best_score = -np.inf
                    best_idx = 0
                    best_r2 = -np.inf

                    for idx in range(len(eqs)):
                        try:
                            # Use model.predict to get predictions for this equation
                            # model.predict handles multi-target correctly if we pass index and target
                            cache_key = (t_idx, idx)
                            if cache_key not in prediction_cache:
                                if len(all_eqs) > 1:
                                    # Multi-target predict
                                    # Check if the model is from deeppysr or standard pysr
                                    # Standard pysr 0.x might not support 'target' in predict,
                                    # but it supports multiple outputs in one predict call if index is a list?
                                    # Actually, for standard pysr, we can just call predict(X, index=idx)
                                    # and it returns a 2D array if it's a multi-target model.
                                    # 1. Try passing index directly (works for some versions, returns 2D if multi-target)
                                    try:
                                        y_pred_all = model.predict(X, index=idx)
                                        if isinstance(y_pred_all, (list, tuple)) and len(y_pred_all) > t_idx:
                                             y_pred = y_pred_all[t_idx]
                                        elif hasattr(y_pred_all, "ndim") and y_pred_all.ndim == 2:
                                            y_pred = y_pred_all[:, t_idx]
                                        else:
                                            y_pred = y_pred_all
                                    except Exception:
                                        # 2. Try passing indices as a list (common for newer multi-output PySR)
                                        try:
                                            indices = [None] * len(all_eqs)
                                            indices[t_idx] = idx
                                            y_pred_all = model.predict(X, index=indices)
                                            if isinstance(y_pred_all, (list, tuple)) and len(y_pred_all) > t_idx:
                                                 y_pred = y_pred_all[t_idx]
                                            elif hasattr(y_pred_all, "ndim") and y_pred_all.ndim == 2:
                                                y_pred = y_pred_all[:, t_idx]
                                            else:
                                                y_pred = y_pred_all
                                        except Exception:
                                            # 3. Fallback for internal deeppysr
                                            try:
                                                try:
                                                    y_pred = model.predict(X, index=idx, target=t_idx)
                                                except TypeError:
                                                    # Fallback if 'target' is not a keyword arg
                                                    y_pred_all = model.predict(X, index=idx)
                                                    if hasattr(y_pred_all, "ndim") and y_pred_all.ndim == 2:
                                                        y_pred = y_pred_all[:, t_idx]
                                                    elif isinstance(y_pred_all, (list, tuple)):
                                                        y_pred = y_pred_all[t_idx]
                                                    else:
                                                        y_pred = y_pred_all
                                            except Exception as e:
                                                # 4. If everything fails, maybe we can't get individual predictions
                                                # for specific equations in multi-output mode easily
                                                print(f"[DeepPySR] Warning: Could not get individual prediction for target {t_idx} index {idx}: {e}")
                                                y_pred = np.zeros(X.shape[0])
                                else:
                                    y_pred = model.predict(X, index=idx)

                                # Handle NaNs and Infs in predictions
                                y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=1e10, neginf=-1e10)

                                unique_fit = np.unique(cur_y_fit)
                                if len(unique_fit) > 2 and np.all(np.equal(np.mod(cur_y_fit, 1), 0)):
                                    y_pred_eval = np.round(y_pred)
                                else:
                                    y_pred_eval = y_pred

                                prediction_cache[cache_key] = (y_pred, y_pred_eval)
                            else:
                                y_pred, y_pred_eval = prediction_cache[cache_key]

                            r2 = r2_score(cur_y_fit, y_pred_eval)
                            
                            # Calculate F1 score for classification
                            try:
                                # We assume it's classification if y is binary or multiclass integers
                                if len(np.unique(cur_y_fit)) <= 10: # Heuristic for classification
                                    f1 = f1_score(cur_y_fit, y_pred_eval, average='weighted')
                                else:
                                    f1 = 0.0
                            except Exception:
                                f1 = 0.0

                            complexity = eqs.iloc[idx].get("complexity", 1)

                            safe_r2 = max(0.0001, r2)
                            score = (safe_r2 ** r2w) * np.exp(-lam * (complexity - 1))

                            if score > best_score:
                                best_score = score
                                best_r2 = r2
                                best_idx = idx
                        except Exception as e:
                            print(f"[DeepPySR] Warning: Error calculating Score for target {target_name} equation {idx}: {e}")
                            continue

                    if best_score == -np.inf:
                        best_idx = 0
                        best_r2 = 0.0
                        best_score = 0.0

                    best = eqs.iloc[best_idx]
                    formula = str(best["equation"]) if "equation" in best else str(best.get("sympy_format", ""))
                    
                    # Pre-process formula to replace constant functions with symbols for sp.sympify
                    if self.extra_constants:
                        import re
                        for const_name in self.extra_constants:
                            clean_name = const_name.replace('-', '_')
                            # Match clean_name followed by balanced parentheses
                            # We use a simple non-greedy match for now, as nested parentheses in constant calls are unlikely
                            formula = re.sub(rf'\b{clean_name}\s*\([^)]+\)', clean_name, formula)

                    try:
                        # model.sympy(best_idx) might need target for multi-output
                        if len(all_eqs) > 1:
                            try:
                                sym_expr = model.sympy(best_idx, target=t_idx)
                            except Exception:
                                # Fallback if target is not supported
                                try:
                                    sym_expr_list = model.sympy(best_idx)
                                    if isinstance(sym_expr_list, list):
                                        sym_expr = sym_expr_list[t_idx]
                                    else:
                                        sym_expr = sym_expr_list
                                except Exception:
                                    sym_expr = sp.sympify(formula)
                        else:
                             sym_expr = model.sympy(best_idx)
                    except Exception:
                        sym_expr = sp.sympify(formula)

                    target_results.append({
                        "sym_expr": sym_expr,
                        "score": best_score,
                        "loss": float(best.get("loss", 1e10)),
                        "complexity": int(best.get("complexity", -1)),
                        "r2": best_r2,
                        "f1": f1,
                        "pareto_r2_weight": r2w,
                        "pareto_lambda": lam
                    })
            multi_target_results[target_name] = target_results

        return multi_target_results

    def _process_fit_results(self, target_name, results, layer, parent_name, X_input_all, cols, queue):
        """Processes results from _fit_provider and updates relationships and queue."""
        is_root = (isinstance(self.target_name_, list) and target_name in self.target_name_) or \
                  (not isinstance(self.target_name_, list) and target_name == self.target_name_)

        # Identify the best result for queue propagation (highest R2 or F1)
        best_res_idx = 0
        if results:
            is_classification = any(r.get("f1", 0) > 0 for r in results)
            if is_classification:
                best_res_idx = max(range(len(results)), key=lambda i: results[i].get("f1", -np.inf))
            else:
                best_res_idx = max(range(len(results)), key=lambda i: results[i].get("r2", -np.inf))

        for i, res in enumerate(results):
            sym_expr = res["sym_expr"]
            score = res["score"]
            loss = res["loss"]
            complexity = res["complexity"]
            r2 = res["r2"]
            r2w = res.get("pareto_r2_weight")
            lam = res.get("pareto_lambda")

            # Ensure sym_expr is a sympy expression
            if not hasattr(sym_expr, "xreplace"):
                sym_expr = sp.sympify(sym_expr)

            # Replace our custom constants with their original names before mapping variables
            if self.extra_constants:
                # Pre-fetch constants for speed
                # PySRRegressor is imported in _fit_provider but we might not have it here easily
                # Let's use a dummy to get the map if needed, or just define it here.
                # Actually PySRRegressor is in .sr
                try:
                    from .sr import PySRRegressor
                    reg = PySRRegressor()
                    const_map = reg._constant_map
                except ImportError:
                    const_map = {}

                for const_name in self.extra_constants:
                    clean_name = const_name.replace('-', '_')
                    # 1. Replace the unary operator function versions
                    for func in sym_expr.atoms(sp.Function):
                        if str(func.func) == clean_name:
                            sym_expr = sym_expr.xreplace({func: sp.Symbol(clean_name)})
                    
                    # 2. Encourage found constants by replacing them if they are close
                    if clean_name in const_map:
                        target_val = const_map[clean_name]
                        for n in sym_expr.atoms(sp.Number):
                            val = float(n)
                            if abs(val - target_val) < self.extra_constants_tolerance * max(1.0, abs(target_val)):
                                sym_expr = sym_expr.xreplace({n: sp.Symbol(clean_name)})

            # Round remaining coefficients
            if hasattr(sym_expr, "atoms"):
                for n in list(sym_expr.atoms(sp.Number)):
                    sym_expr = sym_expr.xreplace({n: sp.Float(round(float(n), self.decimal))})
            
            mapping = {}
            for k in range(len(cols)):
                mapping[sp.Symbol(f"x{k}")] = sp.Symbol(f"x{cols[k]}")

            if hasattr(sym_expr, "xreplace"):
                sym_expr = sym_expr.xreplace(mapping)

            involved = sorted({str(s) for s in sym_expr.free_symbols}) if hasattr(sym_expr, "free_symbols") else []
            is_best = (i == best_res_idx)
            is_primary = (i == 0)

            if is_primary and is_redundant(target_name, sym_expr, self.relationships_, layer=layer):
                print(f"Relationship for {target_name} is redundant. Skipping.")
                # Important: don't 'break' as it would skip OTHER targets if processed in batch
                # But here we are in a loop over grid search results for a SINGLE target.
                # So break is actually correct for THIS target.
                break

            relationship = {
                "target": target_name,
                "target_symbol": sp.Symbol(target_name),
                "layer": layer,
                "sympy": sym_expr,
                "formula": str(sym_expr),
                "involved": involved,
                "score": score,
                "loss": loss,
                "complexity": complexity,
                "r2": r2,
                "f1": res.get("f1", 0.0),
                "pareto_r2_weight": r2w,
                "pareto_lambda": lam
            }

            if is_best and not is_root and score < self.stopping_score:
                print(f"Goal reached for {target_name} (score={score:.2f} < {self.stopping_score}). Leaf node.")
                self.relationships_.append(relationship)
                continue

            self.relationships_.append(relationship)

            if is_best and layer < self.max_layers:
                for vname in involved:
                    try:
                        v_idx = int(vname[1:])
                        queue.append((vname, X_input_all[:, v_idx], layer + 1, target_name))
                    except (ValueError, IndexError):
                        continue

    def fit(self, X, y):
        if isinstance(y, pd.Series):
            self.target_name_ = str(y.name) if y.name else "y"
            y_input = y.values.astype(np.float64)
        elif isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                self.target_name_ = str(y.columns[0])
                y_input = y.values.flatten().astype(np.float64)
            else:
                self.target_name_ = [str(c) for c in y.columns]
                y_input = y.values.astype(np.float64)
        else:
            y_input = np.array(y).astype(np.float64)
            if y_input.ndim == 1:
                self.target_name_ = "y"
            else:
                self.target_name_ = [f"y{i}" for i in range(y_input.shape[1])]

        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = [str(c) for c in X.columns.tolist()]
            X_input_all = X.values.astype(np.float64)
        else:
            self.feature_names_in_ = [f"x{i}" for i in range(X.shape[1])]
            X_input_all = X.astype(np.float64)

        self.n_features_in_ = X_input_all.shape[1]
        ensure_output_dir(self.output_dir)
        
        # If not warm_start, reset relationships
        if not self.warm_start:
            self.relationships_ = []
        else:
             # In warm_start mode, we might want to clear old relationships
             # to avoid duplicates if we are re-fitting the same layers.
             # However, we only re-fit if the queue is empty.
             # For now, let's keep it simple: always start fresh relationships
             # but the UNDERLYING models are warm-started.
             self.relationships_ = []
        
        # Initialize queue with all targets
        queue = []
        if isinstance(self.target_name_, list):
            # Fit all root targets together
            print(f"--- Fitting root targets {self.target_name_} at layer 1 ---")
            try:
                # Guard against 0 features for root targets
                if X_input_all.shape[1] == 0:
                     raise ValueError("Cannot fit model with 0 features.")

                multi_results = self._fit_provider(X_input_all, y_input, self.target_name_)
                for target_name in self.target_name_:
                    results = multi_results[target_name]
                    self._process_fit_results(target_name, results, 1, None, X_input_all, list(range(X_input_all.shape[1])), queue)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Error modeling root targets: {e}")
                raise e
        else:
            # Guard against 0 features for root target
            if X_input_all.shape[1] == 0:
                 raise ValueError("Cannot fit model with 0 features.")
            queue.append((self.target_name_, y_input, 1, None))
            
        processed_targets = set()
        if isinstance(self.target_name_, list):
            processed_targets.update(self.target_name_)
        else:
            # We don't add it yet as it's in the queue to be processed
            pass

        while queue:
            target_name, target_y, layer, parent_name = queue.pop(0)
            if layer > self.max_layers:
                continue

            # Skip if target already processed, but allow roots to be re-processed if they appear as features
            is_root = (isinstance(self.target_name_, list) and target_name in self.target_name_) or \
                      (not isinstance(self.target_name_, list) and target_name == self.target_name_)
            
            if target_name in processed_targets and not is_root:
                continue
            processed_targets.add(target_name)

            print(f"--- Fitting {target_name} at layer {layer} ---")

            # For non-root targets, we still fit one by one for now as they might have different feature masks
            # though in current DeepPySR they mostly use all features (minus themselves).
            try:
                idx = -1
                if not is_root:
                    try:
                        idx = int(target_name[1:])
                    except (ValueError, IndexError):
                        idx = -1
                
                parent_idx = None
                if parent_name and parent_name.startswith("x") and not ((isinstance(self.target_name_, list) and parent_name in self.target_name_) or (not isinstance(self.target_name_, list) and parent_name == self.target_name_)):
                    try:
                        parent_idx = int(parent_name[1:])
                    except (ValueError, IndexError):
                        pass

                cols = [j for j in range(X_input_all.shape[1]) if j != idx and j != parent_idx]
                
                # Guard against 0 features: if no features are left (e.g. single feature data where we exclude itself),
                # we skip fitting this target as it can't be decomposed further.
                if not cols:
                    print(f"Skipping {target_name} at layer {layer}: no features left to fit.")
                    continue

                X_fit = X_input_all[:, cols]

                multi_results = self._fit_provider(X_fit, target_y, target_name)
                results = multi_results[target_name]
                self._process_fit_results(target_name, results, layer, parent_name, X_input_all, cols, queue)

            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Error modeling {target_name}: {e}")
                raise e

        self.save_relationships()
        # Populate equations_ with the best relationship (highest R2/F1 and highest score) for the root target
        if self.relationships_:
            root_name = self.target_name_[0] if isinstance(self.target_name_, list) else self.target_name_
            root_rels = [r for r in self.relationships_ if r['target'] == root_name]
            if root_rels:
                # Select the one with highest R2 or F1
                is_classification = any(r.get('f1', 0) > 0 for r in root_rels)
                if is_classification:
                    best_metric_rel = max(root_rels, key=lambda x: x.get('f1', -np.inf))
                else:
                    best_metric_rel = max(root_rels, key=lambda x: x.get('r2', -np.inf))
                
                best_score_rel = max(root_rels, key=lambda x: x.get('score', -np.inf))
                
                # Use a unique list of candidate relationships
                candidates = []
                # First one is highest metric (R2 or F1)
                candidates.append(best_metric_rel)
                # Second one is highest score, if different
                if best_score_rel["formula"] != best_metric_rel["formula"]:
                    candidates.append(best_score_rel)
                
                # We create a DataFrame that PySR expects for equations_
                self.equations_ = pd.DataFrame([
                    {
                        "equation": rel["formula"],
                        "sympy_format": rel["sympy"],
                        "loss": rel["loss"],
                        "score": rel["score"],
                        "complexity": rel["complexity"],
                        "r2": rel.get("r2", 0.0),
                        "f1": rel.get("f1", 0.0)
                    }
                    for rel in candidates
                ])
                # For user convenience, also set a single best equation string attribute (the one with highest metric)
                self._equation = best_metric_rel["formula"]
                
                # These attributes are often checked by PySR or scikit-learn
                self.nout_ = len(self.target_name_) if isinstance(self.target_name_, list) else 1
                self.selection_mask_ = np.ones(self.n_features_in_, dtype=bool)
        # print(self._equation)
        return self

    def _get_mapped_relationships(self):
        """Returns a copy of relationships with original variable names."""
        if not hasattr(self, "feature_names_in_"):
            return self.relationships_
            
        # Create a mapping from internal names to feature names
        # Internal names are always x0, x1, ... x{n-1}
        # But DeepPySR might return x1, x2, ...
        # Based on deeppysr/sr.py, it converts x1 -> x0, x2 -> x1, etc.
        # So we should be getting x0, x1, ... in the relationships_
        mapping = {f"x{i}": name for i, name in enumerate(self.feature_names_in_)}
        
        # Sort internal names by length descending to avoid partial replacements (e.g., x10 replacing x1)
        internal_names = sorted(mapping.keys(), key=len, reverse=True)
        
        mapped_rels = []
        for rel in self.relationships_:
            new_rel = rel.copy()
            
            # Map target if it's an internal name like xi
            if new_rel["target"] in mapping:
                new_rel["target"] = mapping[new_rel["target"]]
            
            # Ensure sym_expr is a sympy expression
            if not hasattr(new_rel["sympy"], "xreplace"):
                new_rel["sympy"] = sp.sympify(new_rel["sympy"])

            # Map sympy formula using SymPy's xreplace with symbols
            # xreplace with symbols is safe against partial name matches.
            sym_mapping = {sp.Symbol(f"x{i}"): sp.Symbol(name) for i, name in enumerate(self.feature_names_in_)}

            if hasattr(new_rel["sympy"], "xreplace"):
                new_rel["sympy"] = new_rel["sympy"].xreplace(sym_mapping)
            new_rel["formula"] = str(new_rel["sympy"])
            
            # If target_name is a root target, also map it to its original name
            if isinstance(self.target_name_, list):
                # Find which original target this is
                try:
                    if new_rel["target"].startswith("y"):
                        t_idx = int(new_rel["target"][1:])
                        if t_idx < len(self.target_name_):
                            new_rel["target"] = self.target_name_[t_idx]
                except (ValueError, IndexError):
                    pass

            # Map involved
            if hasattr(new_rel["sympy"], "free_symbols"):
                new_rel["involved"] = sorted({str(s) for s in new_rel["sympy"].free_symbols})

            mapped_rels.append(new_rel)
        return mapped_rels

    def save_relationships(self, filename="relationships.csv"):
        path = os.path.join(self.output_dir, filename)
        mapped_rels = self._get_mapped_relationships()
        columns = ["layer", "target", "formula", "involved", "score", "r2", "f1", "loss", "complexity", "pareto_r2_weight", "pareto_lambda"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for r in mapped_rels:
                row = {col: r.get(col) for col in columns}
                # Format involved as a string if it's a list
                if isinstance(row["involved"], list):
                    row["involved"] = ", ".join(row["involved"])
                writer.writerow(row)



    def plot(self, filename="hierarchy.png", target_variable=None, pareto_r2_weight=None, pareto_lambda=None):
        if target_variable is None:
            target_variable = getattr(self, "target_name_", "y")
        feature_names = getattr(self, "feature_names_in_", None)
        
        # Default values for grid search selection if not specified
        r2w = pareto_r2_weight if pareto_r2_weight is not None else self.pareto_r2_weight
        lam = pareto_lambda if pareto_lambda is not None else self.pareto_lambda

        mapped_rels = self._get_mapped_relationships()
        
        # Filter relationships based on the specified r2w and lambda if multiple exist
        # We only filter if the relationship has these keys (old models might not)
        if mapped_rels and "pareto_r2_weight" in mapped_rels[0]:
            filtered_rels = []
            
            # If multiple weights were used, we might want to pick the best one overall
            # if specific r2w/lam were not requested in the plot call.
            use_best_overall = (pareto_r2_weight is None and pareto_lambda is None and 
                                (isinstance(self.pareto_r2_weight, list) or isinstance(self.pareto_lambda, list)))

            if use_best_overall:
                # Group by target and pick best for each
                targets = set(r["target"] for r in mapped_rels)
                for t in targets:
                    target_rels = [r for r in mapped_rels if r["target"] == t]
                    is_classification = any(r.get("f1", 0) > 0 for r in target_rels)
                    if is_classification:
                        best = max(target_rels, key=lambda r: r.get("f1", -np.inf))
                    else:
                        best = max(target_rels, key=lambda r: r.get("r2", -np.inf))
                    filtered_rels.append(best)
            else:
                # If there are multiple relationships for the same target, we pick the one matching r2w/lam
                for rel in mapped_rels:
                    if rel.get("pareto_r2_weight") == r2w and rel.get("pareto_lambda") == lam:
                        filtered_rels.append(rel)
            
            mapped_rels = filtered_rels

        if not mapped_rels and (not feature_names):
            print(f"No relationships found for r2w={r2w}, lambda={lam}.")
            return
        path = os.path.join(self.output_dir, filename)
        plot_n_layer_graph(mapped_rels, path, feature_names=feature_names, target_variable=target_variable)
        print(f"Plot saved to {path}")

    def plot_circle(self, filename="circle.png", target_variable=None, pareto_r2_weight=None, pareto_lambda=None):
        if target_variable is None:
            target_variable = getattr(self, "target_name_", "y")
        feature_names = getattr(self, "feature_names_in_", None)
        
        # Default values for grid search selection if not specified
        r2w = pareto_r2_weight if pareto_r2_weight is not None else self.pareto_r2_weight
        lam = pareto_lambda if pareto_lambda is not None else self.pareto_lambda

        mapped_rels = self._get_mapped_relationships()
        
        # Filter relationships based on the specified r2w and lambda
        if mapped_rels and "pareto_r2_weight" in mapped_rels[0]:
            filtered_rels = []
            
            use_best_overall = (pareto_r2_weight is None and pareto_lambda is None and 
                                (isinstance(self.pareto_r2_weight, list) or isinstance(self.pareto_lambda, list)))

            if use_best_overall:
                # Group by target and pick best for each
                targets = set(r["target"] for r in mapped_rels)
                for t in targets:
                    target_rels = [r for r in mapped_rels if r["target"] == t]
                    is_classification = any(r.get("f1", 0) > 0 for r in target_rels)
                    if is_classification:
                        best = max(target_rels, key=lambda r: r.get("f1", -np.inf))
                    else:
                        best = max(target_rels, key=lambda r: r.get("r2", -np.inf))
                    filtered_rels.append(best)
            else:
                for rel in mapped_rels:
                    if rel.get("pareto_r2_weight") == r2w and rel.get("pareto_lambda") == lam:
                        filtered_rels.append(rel)
            mapped_rels = filtered_rels

        if not mapped_rels and (not feature_names):
            print(f"No relationships found for r2w={r2w}, lambda={lam}.")
            return
        path = os.path.join(self.output_dir, filename)
        
        plot_circlize(mapped_rels, path, feature_names=feature_names, target_variable=target_variable)
        print(f"Plot saved to {path}")

    def sympy(self, pareto_r2_weight=None, pareto_lambda=None):
        """Returns the SymPy expression(s) for the top-level relationship(s)."""
        if not self.relationships_:
            return None
            
        r2w = pareto_r2_weight if pareto_r2_weight is not None else self.pareto_r2_weight
        lam = pareto_lambda if pareto_lambda is not None else self.pareto_lambda

        # Helper to find relationship matching r2w and lam
        def find_rel(target):
            matches = [r for r in self.relationships_ if r['target'] == target]
            if not matches:
                return None
            
            if "pareto_r2_weight" in matches[0]:
                # If specific weights are provided in the call, use them
                if pareto_r2_weight is not None or pareto_lambda is not None:
                    for m in matches:
                        if m.get("pareto_r2_weight") == r2w and m.get("pareto_lambda") == lam:
                            return m
                
                # Otherwise, if we have multiple weights in self, pick the best one
                if isinstance(self.pareto_r2_weight, list) or isinstance(self.pareto_lambda, list):
                    is_classification = any(r.get("f1", 0) > 0 for r in matches)
                    if is_classification:
                        return max(matches, key=lambda r: r.get("f1", -np.inf))
                    else:
                        return max(matches, key=lambda r: r.get("r2", -np.inf))
                
                # Standard case: single weights
                for m in matches:
                    if m.get("pareto_r2_weight") == r2w and m.get("pareto_lambda") == lam:
                        return m
            return matches[0]

        if isinstance(self.target_name_, list):
            exprs = {}
            for name in self.target_name_:
                rel = find_rel(name)
                if rel:
                    expr = rel['sympy']
                    if hasattr(self, "feature_names_in_"):
                        prefix = "x"
                        sym_mapping = {sp.Symbol(f"{prefix}{i}"): sp.Symbol(name) for i, name in enumerate(self.feature_names_in_)}
                        expr = expr.xreplace(sym_mapping)
                    exprs[name] = expr
            return exprs
        else:
            y_rel = find_rel(self.target_name_)
            if not y_rel:
                return None
            
            expr = y_rel['sympy']
            if not hasattr(self, "feature_names_in_"):
                return expr
                
            # Internal deeppysr returns symbols as x0, x1, ...
            # which we already mapped to the correct layer-relative x{cols[k]} in _process_fit_results.
            # Now we map those to original feature names for the final output.
            prefix = "x"
            mapping = {sp.Symbol(f"{prefix}{i}"): sp.Symbol(name) for i, name in enumerate(self.feature_names_in_)}
            return expr.xreplace(mapping)

    def latex(self, pareto_r2_weight=None, pareto_lambda=None):
        """Returns the LaTeX representation of the top-level relationship."""
        s = self.sympy(pareto_r2_weight=pareto_r2_weight, pareto_lambda=pareto_lambda)
        return sp.latex(s) if s else ""