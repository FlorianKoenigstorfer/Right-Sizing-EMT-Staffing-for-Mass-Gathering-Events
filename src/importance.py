"""MDI + permutation importance, aggregated back to original predictor names."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.preprocessing import aggregate_importance


def compute_importance(tree, X, y, mapping, n_repeats=30, random_state=42):
    """Return DataFrame of MDI and grouped permutation importance per source predictor."""
    mdi_raw = pd.Series(tree.feature_importances_, index=X.columns)
    mdi = aggregate_importance(mdi_raw, mapping)

    baseline = r2_score(y, tree.predict(X))

    # Group X columns by source predictor, preserving X's column order so one-hot
    # rows stay contiguous and are permuted as a single block.
    groups = {}
    for col in X.columns:
        groups.setdefault(mapping[col], []).append(col)

    rng = np.random.default_rng(random_state)
    n = len(X)
    perm_mean = {}
    perm_std = {}
    for src, cols in groups.items():
        scores = np.empty(n_repeats)
        for i in range(n_repeats):
            X_perm = X.copy()
            idx = rng.permutation(n)
            # Reorder all dummy columns of this predictor by the same row permutation,
            # so a one-hot row vector moves as a block and stays internally consistent.
            X_perm[cols] = X[cols].to_numpy()[idx]
            scores[i] = baseline - r2_score(y, tree.predict(X_perm))
        perm_mean[src] = scores.mean()
        perm_std[src] = scores.std()

    perm_mean = pd.Series(perm_mean)
    perm_std = pd.Series(perm_std)

    out = pd.DataFrame({
        "variable": mdi.index,
        "mdi": mdi.values,
        "permutation_mean": perm_mean.reindex(mdi.index).values,
        "permutation_std": perm_std.reindex(mdi.index).values,
    })
    return out
