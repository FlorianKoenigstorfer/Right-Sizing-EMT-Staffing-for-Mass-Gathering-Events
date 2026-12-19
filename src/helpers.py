"""Paths, schema, data loading, CART search/pruning, CV, metrics and the staffing calculator.

Everything the project reads or writes lives under data/ (see README -> Data).
"""

import importlib.metadata as md
import math
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import (GroupKFold, KFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import resample

# === paths ===

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/raw/Scheers_2022_synthetic_dataset_with_EMTs.xlsx"
PROCESSED_DIR = ROOT / "data/processed"
FIG_DIR = ROOT / "data/outputs/figures"
MODELS_DIR = ROOT / "data/outputs/models"
for _d in (PROCESSED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
# PyCaret opens its log file at import time; import this module first so the file lands under data/
os.environ.setdefault("PYCARET_CUSTOM_LOGGING_PATH", str(ROOT / "data/outputs/logs.log"))

# === schema ===

RANDOM_STATE = 42
PPR_TARGET = "PPR_per_10000"
TTHR_TARGET = "TTHR_per_10000"

NOMINAL = {
    "mg_category": ["city festival", "indoor dance", "indoor EDM",
                    "outdoor EDM", "outdoor music", "sports event"],
    "age_class": ["children", "young adults", "middle adults", "mixed/family"],
    "timing": ["day", "night", "day+night"],
    "indoor_outdoor": ["indoor", "outdoor"],
    "bounded_unbounded": ["bounded", "unbounded"],
    "camping": ["no", "yes"],
    "season": ["winter", "spring", "summer", "autumn"],
}
ORDERED = {
    "n_days_class": ["1", "2", "3+"],
    "alcohol": ["none", "limited", "unlimited"],
}
ATTENDANCE_LABELS = ["<10000", "10000-20000", "20000-30000",
                     "30000-100000", "100000-1000000", ">1000000"]
ATTENDANCE_BINS = [0, 10000, 20000, 30000, 100000, 1000000, np.inf]
ORDINAL = {"attendance_class": ATTENDANCE_LABELS, **ORDERED}
CATEGORIES = {**NOMINAL, **ORDINAL}

# how encode_features treats each predictor
ONE_HOT = ["mg_category", "age_class", "timing"]
BINARY = {"indoor_outdoor": "outdoor", "bounded_unbounded": "bounded", "camping": "yes"}
NUMERIC = ["distance_hospital_km", "time_hospital_min", "predicted_PPR"]

PPR_PREDICTORS = ["mg_category", "attendance_class", "n_days_class", "age_class", "timing",
                  "alcohol", "camping", "indoor_outdoor", "bounded_unbounded"]
TTHR_PREDICTORS = PPR_PREDICTORS + NUMERIC

# PyCaret splits the same predictors into nominal (one-hot) and ordinal (integer codes)
PC_NOMINAL = ONE_HOT + list(BINARY)
CATEGORICAL = PC_NOMINAL + list(ORDINAL)

MIN_SAMPLES_LEAF = 30
N_BOOT = 100
METRIC_ORDER = ["r2", "mae", "p90_abs_err", "frac_severe_under", "frac_severe_over", "loco_r2"]


def print_env(*extra_packages):
    """Print the Python version and the versions of the packages the results depend on."""
    pkgs = ["numpy", "pandas", "scikit-learn", *extra_packages]
    print(f"Python {platform.python_version()} | " + ", ".join(f"{p} {md.version(p)}" for p in pkgs))


# === data and encoding ===

def _categorical(values, col):
    """Cast to the schema's category order (ordered for ordinal columns)."""
    return pd.Categorical(values, categories=CATEGORIES[col], ordered=col in ORDINAL)


def load_event_data():
    """Read the Event Data sheet, apply the canonical category orders and derive attendance_class."""
    df = pd.read_excel(DATA_FILE, sheet_name="Event Data")
    df["attendance_class"] = pd.cut(df["attendance"], bins=ATTENDANCE_BINS,
                                    labels=ATTENDANCE_LABELS, right=False)
    for col in CATEGORIES:
        df[col] = _categorical(df[col], col)
    return df


def encode_features(df, predictors):
    """Return (X, mapping): X is numeric for sklearn, mapping links each X column to its source predictor."""
    parts = []
    mapping = {}
    for col in predictors:
        if col in ONE_HOT:
            dummies = pd.get_dummies(df[col], prefix=col, dtype=int)
            parts.append(dummies)
            mapping.update({d: col for d in dummies.columns})
        elif col in ORDINAL:
            parts.append(df[col].cat.codes.rename(col).to_frame())
            mapping[col] = col
        elif col in BINARY:
            parts.append((df[col] == BINARY[col]).astype(int).rename(col).to_frame())
            mapping[col] = col
        elif col in NUMERIC:
            parts.append(df[col].to_frame())
            mapping[col] = col
    return pd.concat(parts, axis=1), mapping


def make_scenario_row(sc):
    """One-row DataFrame with the training categorical dtypes so encode_features gives the training columns."""
    row = pd.DataFrame([{k: v for k, v in sc.items() if k not in ("name", "planned_emts")}])
    row["attendance_class"] = pd.cut(row["attendance"], bins=ATTENDANCE_BINS,
                                     labels=ATTENDANCE_LABELS, right=False)
    for col in PPR_PREDICTORS:
        row[col] = _categorical(row[col], col)
    return row


# === CART: grid search (02) ===

def make_cart(y, min_samples_split, max_depth):
    """CART with rpart's cp = 0.01 expressed as min_impurity_decrease = cp * Var(y).

    rpart compares the relative impurity decrease against cp; sklearn compares the weighted
    absolute decrease against this product, which is equivalent in scale.
    """
    return DecisionTreeRegressor(
        min_samples_split=min_samples_split, max_depth=max_depth,
        min_impurity_decrease=0.01 * y.var(), criterion="squared_error",
        random_state=RANDOM_STATE,
    )


def grid_search_cart(X, y):
    """Sweep min_samples_split 5-20 x max_depth 8-15 (128 combinations) with 10-fold CV; tidy DataFrame."""
    rows = []
    for ms in range(5, 21):
        for md_ in range(8, 16):
            tree = make_cart(y, ms, md_)
            cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
            scores_mse = cross_val_score(tree, X, y, cv=cv, scoring="neg_mean_squared_error")
            scores_r2 = cross_val_score(tree, X, y, cv=cv, scoring="r2")
            rows.append({"minsplit": ms, "maxdepth": md_,
                         "mean_cv_mse": -scores_mse.mean(), "std_cv_mse": scores_mse.std(),
                         "mean_cv_r2": scores_r2.mean()})
    return pd.DataFrame(rows)


def pick_best(grid_df):
    """Row with min mean_cv_mse; ties broken by larger minsplit then smaller maxdepth (parsimony)."""
    return grid_df.sort_values(by=["mean_cv_mse", "minsplit", "maxdepth"],
                               ascending=[True, False, True]).iloc[0]


def compute_importance(tree, X, y, mapping):
    """MDI and grouped permutation importance (30 repeats) per source predictor."""
    mdi = pd.Series(tree.feature_importances_, index=X.columns).groupby(mapping).sum()
    baseline = r2_score(y, tree.predict(X))

    # one-hot columns of a predictor are permuted as one block so rows stay consistent
    groups = {}
    for col in X.columns:
        groups.setdefault(mapping[col], []).append(col)

    rng = np.random.default_rng(RANDOM_STATE)
    n = len(X)
    perm_mean, perm_std = {}, {}
    for src, cols in groups.items():
        scores = np.empty(30)
        for i in range(30):
            X_perm = X.copy()
            X_perm[cols] = X[cols].to_numpy()[rng.permutation(n)]
            scores[i] = baseline - r2_score(y, tree.predict(X_perm))
        perm_mean[src] = scores.mean()
        perm_std[src] = scores.std()

    return pd.DataFrame({
        "variable": mdi.index,
        "mdi": mdi.values,
        "permutation_mean": pd.Series(perm_mean).reindex(mdi.index).values,
        "permutation_std": pd.Series(perm_std).reindex(mdi.index).values,
    })


# === CART: ccp_alpha pruning, stability, CV (02b) ===

def pruned_cart(ccp_alpha=0.0):
    """CART with the fixed leaf-size floor; ccp_alpha=0 gives the deep tree."""
    return DecisionTreeRegressor(ccp_alpha=ccp_alpha, min_samples_leaf=MIN_SAMPLES_LEAF,
                                 random_state=RANDOM_STATE)


def ccp_alpha_cv_path(X, y, cv):
    """CV every ccp_alpha on the pruning path of a deep tree; DataFrame indexed by ccp_alpha."""
    deep = pruned_cart().fit(X, y)
    alphas = np.unique(deep.cost_complexity_pruning_path(X, y).ccp_alphas)[:-1]
    cv_splits = list(cv)  # same folds for every alpha; also gives n_splits for the 1-SE rule
    rows = []
    for a in alphas:
        est = pruned_cart(a)
        mse_scores = -cross_val_score(est, X, y, cv=cv_splits, scoring="neg_mean_squared_error")
        r2_scores = cross_val_score(est, X, y, cv=cv_splits, scoring="r2")
        est.fit(X, y)
        rows.append({"ccp_alpha": float(a), "mean_cv_mse": float(mse_scores.mean()),
                     "std_cv_mse": float(mse_scores.std(ddof=1)),
                     "mean_cv_r2": float(r2_scores.mean()),
                     "n_leaves": int(est.get_n_leaves()), "depth": int(est.get_depth())})
    out = pd.DataFrame(rows).set_index("ccp_alpha")
    out.attrs["n_splits"] = len(cv_splits)
    return out


def pick_one_se(path_df):
    """Breiman's 1-SE rule: alpha_min (argmin CV-MSE) and alpha_1se (largest alpha within 1 SE of it)."""
    mean_mse = path_df["mean_cv_mse"].to_numpy()
    alphas = path_df.index.to_numpy()
    i_min = int(np.argmin(mean_mse))
    se = path_df["std_cv_mse"].to_numpy()[i_min] / np.sqrt(path_df.attrs["n_splits"])
    return {"alpha_min": float(alphas[i_min]),
            "alpha_1se": float(alphas[mean_mse <= mean_mse[i_min] + se].max())}


def bootstrap_tree_stability(X, y, ccp_alpha, mapping):
    """Refit the pruned CART on N_BOOT bootstrap resamples; root variable, leaf count, depth, predictions."""
    rng = np.random.RandomState(RANDOM_STATE)
    n = len(X)
    root_vars = []
    leaf_counts = np.zeros(N_BOOT, dtype=int)
    depths = np.zeros(N_BOOT, dtype=int)
    preds = np.zeros((n, N_BOOT), dtype=float)
    for b in range(N_BOOT):
        seed = int(rng.randint(0, 2**31 - 1))
        Xb, yb = resample(X, y, replace=True, n_samples=n, random_state=seed)
        tree = pruned_cart(ccp_alpha).fit(Xb, yb)
        root_vars.append(mapping[X.columns[tree.tree_.feature[0]]])
        leaf_counts[b] = tree.get_n_leaves()
        depths[b] = tree.get_depth()
        preds[:, b] = tree.predict(X)
    return {"root_var_counts": pd.Series(root_vars).value_counts(), "leaf_counts": leaf_counts,
            "depths": depths, "predictions": pd.DataFrame(preds, index=X.index)}


def make_cv(df):
    """Outcome-decile StratifiedKFold splits for PPR and TTHR (shared by 02b and 03)."""
    ppr_bins = pd.qcut(df[PPR_TARGET], q=10, labels=False, duplicates="drop")
    tthr_bins = pd.qcut(df[TTHR_TARGET].rank(method="first"), q=10, labels=False)  # rank breaks ties
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    return (list(cv.split(np.zeros(len(df)), ppr_bins)),
            list(cv.split(np.zeros(len(df)), tthr_bins)))


# === metrics ===

def operational_metrics(y_true, y_pred, group=None):
    """MAE, p90 abs error, severe under-/over-prediction fractions (observed > 0 only) and R².

    With group, returns a DataFrame with one row per level (plus n), computed by the ungrouped branch.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if group is not None:
        group = pd.Series(group).reset_index(drop=True)
        rows = {}
        for lvl, idx in group.groupby(group, observed=True).groups.items():
            idx = np.asarray(list(idx))
            m = operational_metrics(y_true[idx], y_pred[idx])
            rows[lvl] = {"n": len(idx), **{k: v for k, v in m.items() if k != "n_excluded_zero_obs"}}
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")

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


def evaluate_oof(estimator, X, y, splits, groups):
    """Out-of-fold predictions, overall and per-group operational metrics, leave-one-category-out R²."""
    pred = cross_val_predict(estimator, X, y, cv=splits)
    loco_r2 = cross_val_score(estimator, X, y, cv=GroupKFold(n_splits=groups.nunique()),
                              groups=groups, scoring="r2").mean()
    return (pred, operational_metrics(y, pred), operational_metrics(y, pred, group=groups), loco_r2)


def summary_metrics(overall, loco_r2):
    """The six headline metrics (METRIC_ORDER) for the CART-vs-PyCaret comparison."""
    return {**{k: overall[k] for k in METRIC_ORDER[:-1]}, "loco_r2": loco_r2}


# === staffing calculator (04) ===

def support_check(scenario, training_df):
    """Confirm the scenario's mg_category is known to training and its attendance lies inside that category's range."""
    cat = scenario["mg_category"]
    att = float(scenario["attendance"])
    if cat not in training_df["mg_category"].astype(str).unique():
        return {"in_support": False, "reason": f"mg_category '{cat}' not in training data"}
    cat_att = training_df.loc[training_df["mg_category"] == cat, "attendance"]
    lo, hi = float(cat_att.min()), float(cat_att.max())
    if att < lo or att > hi:
        return {"in_support": False,
                "reason": f"attendance {att:.0f} outside training range [{lo:.0f}, {hi:.0f}] for category '{cat}'"}
    return {"in_support": True, "reason": ""}


def ratio_multipliers(actual, predicted):
    """Low/expected/high multipliers: 10th/50th/90th percentile of pred / actual (actual > 0).

    Empirical because CART leaves carry no uncertainty; 10/90 spans the 22-29% severe
    mispredictions measured in 02b without collapsing to the tails.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    pos = actual > 0
    ratio = predicted[pos] / actual[pos]
    return tuple(float(np.quantile(ratio, q)) for q in (0.10, 0.50, 0.90))


def predict_band(estimator, X_row, multipliers):
    """Point prediction and low/expected/high band from the empirical multipliers; negatives clamped to 0."""
    point = max(float(estimator.predict(X_row)[0]), 0.0)
    lo_m, ex_m, hi_m = multipliers
    return {"point": point, "low": max(point * lo_m, 0.0),
            "expected": max(point * ex_m, 0.0), "high": max(point * hi_m, 0.0)}


def staffing_from_ppr_band(ppr_band, attendance, target_workload_per_emt, planned_emts):
    """Banded PPR to presentations, required EMTs (ceil presentations / target workload) and the planned-vs-required flag."""
    out = {}
    for k in ("low", "expected", "high"):
        pres = ppr_band[k] * attendance / 10000.0
        per_planned = pres / max(planned_emts, 1)
        out[k] = {"presentations": pres,
                  "required_emts": max(math.ceil(pres / target_workload_per_emt), 1),
                  "per_planned_emt": per_planned,
                  "high_load_flag": per_planned > target_workload_per_emt}
    return out


def transport_from_tthr_band(tthr_band, attendance, high_tthr_threshold):
    """Banded TTHR to transport volume; flag TTHR at or above the training 95th percentile (the EDA's High_TTHR)."""
    return {k: {"transport_volume": tthr_band[k] * attendance / 10000.0,
                "elevated_flag": tthr_band[k] >= high_tthr_threshold}
            for k in ("low", "expected", "high")}


def band_flag_label(flags):
    """Compact label for a (low, expected, high) flag triple."""
    lo, ex, hi = flags
    if lo and ex and hi:
        return "all bands"
    if hi and not ex:
        return "pessimistic only"
    if ex and not lo:
        return "expected & pessimistic"
    if any(flags):
        return "some bands"
    return "no"


def display_staffing_table(results_list):
    """Banded staffing table: EMT counts, transport volume, planned-vs-required and elevated-burden flags."""
    rows = []
    for r in results_list:
        pb, tb, ps, tt = r["ppr_band"], r["tthr_band"], r["ppr_staffing"], r["tthr_transport"]
        rows.append({
            "Scenario": r["name"],
            "In support?": "Yes" if r["support"]["in_support"] else "No",
            "PPR low/exp/high": f"{pb['low']:.1f} / {pb['expected']:.1f} / {pb['high']:.1f}",
            "EMTs req l/e/h": f"{ps['low']['required_emts']} / {ps['expected']['required_emts']} / {ps['high']['required_emts']}",
            "Planned EMTs": r["planned_emts"],
            "High first-aid load": band_flag_label([ps[k]["high_load_flag"] for k in ("low", "expected", "high")]),
            "TTHR l/e/h": f"{tb['low']:.2f} / {tb['expected']:.2f} / {tb['high']:.2f}",
            "Transport vol l/e/h": f"{tt['low']['transport_volume']:.1f} / {tt['expected']['transport_volume']:.1f} / {tt['high']['transport_volume']:.1f}",
            "Elevated transport": band_flag_label([tt[k]["elevated_flag"] for k in ("low", "expected", "high")]),
        })
    return pd.DataFrame(rows)
