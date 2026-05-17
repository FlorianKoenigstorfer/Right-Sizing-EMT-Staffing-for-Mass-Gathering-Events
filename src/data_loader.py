"""Load Scheers synthetic event data and apply the canonical category orders."""

import numpy as np
import pandas as pd


_NOMINAL = {
    "mg_category": ["city festival", "indoor dance", "indoor EDM",
                    "outdoor EDM", "outdoor music", "sports event"],
    "age_class": ["children", "young adults", "middle adults", "mixed/family"],
    "timing": ["day", "night", "day+night"],
    "indoor_outdoor": ["indoor", "outdoor"],
    "bounded_unbounded": ["bounded", "unbounded"],
    "camping": ["no", "yes"],
    "season": ["winter", "spring", "summer", "autumn"],
}

_ORDERED = {
    "n_days_class": ["1", "2", "3+"],
    "alcohol": ["none", "limited", "unlimited"],
}

_ATTENDANCE_LABELS = ["<10000", "10000-20000", "20000-30000",
                      "30000-100000", "100000-1000000", ">1000000"]
_ATTENDANCE_BINS = [0, 10000, 20000, 30000, 100000, 1000000, np.inf]


def load_event_data(path):
    """Read the Event Data sheet and apply canonical category orders + attendance_class."""
    df = pd.read_excel(path, sheet_name="Event Data")

    for col, cats in _NOMINAL.items():
        df[col] = pd.Categorical(df[col], categories=cats, ordered=False)
    for col, cats in _ORDERED.items():
        df[col] = pd.Categorical(df[col], categories=cats, ordered=True)

    df["attendance_class"] = pd.cut(
        df["attendance"], bins=_ATTENDANCE_BINS, labels=_ATTENDANCE_LABELS, right=False,
    )
    df["attendance_class"] = pd.Categorical(
        df["attendance_class"], categories=_ATTENDANCE_LABELS, ordered=True,
    )
    return df
