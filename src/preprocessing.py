"""Encode mixed-type predictors for sklearn trees and aggregate dummy importances."""

import pandas as pd

_NOMINAL = ["mg_category", "age_class", "timing"]
_ORDINAL = ["attendance_class", "n_days_class", "alcohol"]
_BINARY = {
    "indoor_outdoor": "outdoor",
    "bounded_unbounded": "bounded",
    "camping": "yes",
}
_NUMERIC = ["distance_hospital_km", "time_hospital_min", "predicted_PPR"]


def encode_features(df, predictors):
    """Return (X, mapping) — X is numeric for sklearn, mapping links each X column to its source predictor."""
    parts = []
    mapping = {}

    for col in predictors:
        if col in _NOMINAL:
            dummies = pd.get_dummies(df[col], prefix=col, dtype=int)
            parts.append(dummies)
            for d in dummies.columns:
                mapping[d] = col
        elif col in _ORDINAL:
            parts.append(df[col].cat.codes.rename(col).to_frame())
            mapping[col] = col
        elif col in _BINARY:
            ref = _BINARY[col]
            parts.append((df[col] == ref).astype(int).rename(col).to_frame())
            mapping[col] = col
        elif col in _NUMERIC:
            parts.append(df[col].to_frame())
            mapping[col] = col

    X = pd.concat(parts, axis=1)
    return X, mapping


def aggregate_importance(importance_series, mapping):
    """Sum importance across dummy columns belonging to each original predictor."""
    return importance_series.groupby(mapping).sum()
