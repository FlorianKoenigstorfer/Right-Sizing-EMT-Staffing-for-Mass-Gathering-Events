"""128-combination CART hyperparameter sweep — sklearn analog of rpart's minsplit/maxdepth/cp."""

import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor


def grid_search_cart(X, y, minsplits=range(5, 21), maxdepths=range(8, 16),
                     cp=0.01, n_folds=10, random_state=42):
    """Sweep min_samples_split × max_depth with 10-fold CV; returns tidy results DataFrame."""
    # min_impurity_decrease = cp * Var(y) is the sklearn analog of rpart's cp threshold:
    # rpart compares relative impurity decrease against cp; sklearn compares the
    # weighted absolute decrease against this product, which is equivalent in scale.
    threshold = cp * y.var()
    rows = []
    for ms in minsplits:
        for md in maxdepths:
            tree = DecisionTreeRegressor(
                min_samples_split=ms,
                max_depth=md,
                min_impurity_decrease=threshold,
                criterion="squared_error",
                random_state=random_state,
            )
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
            scores_mse = cross_val_score(tree, X, y, cv=cv, scoring="neg_mean_squared_error")
            scores_r2 = cross_val_score(tree, X, y, cv=cv, scoring="r2")
            rows.append({
                "minsplit": ms,
                "maxdepth": md,
                "mean_cv_mse": -scores_mse.mean(),
                "std_cv_mse": scores_mse.std(),
                "mean_cv_r2": scores_r2.mean(),
            })
    return pd.DataFrame(rows)


def pick_best(grid_df):
    """Return the row with min mean_cv_mse; ties broken by larger minsplit then smaller maxdepth (parsimony)."""
    return grid_df.sort_values(
        by=["mean_cv_mse", "minsplit", "maxdepth"],
        ascending=[True, False, True],
    ).iloc[0]
