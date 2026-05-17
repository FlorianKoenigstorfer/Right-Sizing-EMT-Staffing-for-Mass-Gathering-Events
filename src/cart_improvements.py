"""ccp_alpha cost-complexity pruning, bootstrap stability, and operational
metrics for the improved CART pipeline in 02b_cart_modeling_improved.ipynb."""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score
from sklearn.utils import resample


# === pruning ===

def ccp_alpha_cv_path(X, y, cv, min_samples_leaf, random_state):
    """Build the ccp_alpha pruning path on a deep tree and evaluate each
    candidate alpha by CV. Returns a DataFrame indexed by ccp_alpha with
    mean_cv_mse, std_cv_mse, mean_cv_r2, n_leaves, depth."""
    deep = DecisionTreeRegressor(min_samples_leaf=min_samples_leaf, random_state=random_state)
    deep.fit(X, y)
    alphas = np.unique(deep.cost_complexity_pruning_path(X, y).ccp_alphas)[:-1]

    # Materialise CV splits once so each alpha sees identical folds; this also
    # makes n_splits introspectable for the 1-SE rule downstream.
    cv_splits = list(cv)

    rows = []
    for a in alphas:
        est = DecisionTreeRegressor(
            ccp_alpha=a, min_samples_leaf=min_samples_leaf, random_state=random_state,
        )
        mse_scores = -cross_val_score(est, X, y, cv=cv_splits, scoring="neg_mean_squared_error")
        r2_scores = cross_val_score(est, X, y, cv=cv_splits, scoring="r2")
        est.fit(X, y)
        rows.append({
            "ccp_alpha": float(a),
            "mean_cv_mse": float(mse_scores.mean()),
            "std_cv_mse": float(mse_scores.std(ddof=1)),
            "mean_cv_r2": float(r2_scores.mean()),
            "n_leaves": int(est.get_n_leaves()),
            "depth": int(est.get_depth()),
        })
    out = pd.DataFrame(rows).set_index("ccp_alpha")
    out.attrs["n_splits"] = len(cv_splits)
    return out


def pick_one_se(path_df):
    """Breiman's 1-SE rule on a ccp_alpha path. Returns dict with keys
    'alpha_min' (argmin CV-MSE) and 'alpha_1se' (largest alpha within 1 SE)."""
    mean_mse = path_df["mean_cv_mse"].to_numpy()
    std_mse = path_df["std_cv_mse"].to_numpy()
    alphas = path_df.index.to_numpy()
    n_splits = int(path_df.attrs.get("n_splits", 10))

    i_min = int(np.argmin(mean_mse))
    se = std_mse[i_min] / np.sqrt(n_splits)
    threshold = mean_mse[i_min] + se
    eligible = alphas[mean_mse <= threshold]
    return {"alpha_min": float(alphas[i_min]), "alpha_1se": float(eligible.max())}


# === stability ===

def bootstrap_tree_stability(X, y, ccp_alpha, min_samples_leaf, n_boot, random_state, mapping):
    """Refit a CART on n_boot bootstrap resamples; record root variable
    (mapped back through `mapping` to the source predictor), leaf count,
    depth, and per-row predictions on the original X."""
    rng = np.random.RandomState(random_state)
    n = len(X)
    root_vars = []
    leaf_counts = np.zeros(n_boot, dtype=int)
    depths = np.zeros(n_boot, dtype=int)
    preds = np.zeros((n, n_boot), dtype=float)

    for b in range(n_boot):
        seed = int(rng.randint(0, 2**31 - 1))
        Xb, yb = resample(X, y, replace=True, n_samples=n, random_state=seed)
        tree = DecisionTreeRegressor(
            ccp_alpha=ccp_alpha, min_samples_leaf=min_samples_leaf, random_state=random_state,
        )
        tree.fit(Xb, yb)
        root_col = X.columns[tree.tree_.feature[0]]
        root_vars.append(mapping.get(root_col, root_col))
        leaf_counts[b] = tree.get_n_leaves()
        depths[b] = tree.get_depth()
        preds[:, b] = tree.predict(X)

    return {
        "root_var_counts": pd.Series(root_vars).value_counts(),
        "leaf_counts": leaf_counts,
        "depths": depths,
        "predictions": pd.DataFrame(preds, index=X.index),
    }


# === metrics ===

def operational_metrics(y_true, y_pred, group=None):
    """Operational error summary: MAE, p90 abs error, severe under- /
    over-prediction fractions (computed only where y_true > 0; events with
    observed = 0 are excluded from those fractions), and R². With no group,
    returns a dict including n_excluded_zero_obs. With group, returns a
    DataFrame with one row per group level plus an `n` column."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if group is None:
        abs_err = np.abs(y_true - y_pred)
        ss_res = ((y_true - y_pred) ** 2).sum()
        ss_tot = ((y_true - y_true.mean()) ** 2).sum()
        pos = y_true > 0
        ratio = y_pred[pos] / y_true[pos]
        return {
            "mae": float(abs_err.mean()),
            "p90_abs_err": float(np.quantile(abs_err, 0.90)),
            "frac_severe_under": float((ratio < 0.75).mean()),
            "frac_severe_over": float((ratio > 1.25).mean()),
            "r2": float(1 - ss_res / ss_tot),
            "n_excluded_zero_obs": int((~pos).sum()),
        }

    group = pd.Series(group).reset_index(drop=True)
    rows = []
    for lvl, idx in group.groupby(group, observed=True).groups.items():
        idx = np.asarray(list(idx))
        yt, yp = y_true[idx], y_pred[idx]
        ae = np.abs(yt - yp)
        ss_res = ((yt - yp) ** 2).sum()
        ss_tot = ((yt - yt.mean()) ** 2).sum()
        pos = yt > 0
        ratio = yp[pos] / yt[pos]
        rows.append({
            "group": lvl,
            "n": int(len(idx)),
            "mae": float(ae.mean()),
            "p90_abs_err": float(np.quantile(ae, 0.90)),
            "frac_severe_under": float((ratio < 0.75).mean()) if pos.any() else float("nan"),
            "frac_severe_over": float((ratio > 1.25).mean()) if pos.any() else float("nan"),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        })
    return pd.DataFrame(rows).set_index("group")
