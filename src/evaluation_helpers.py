"""Staffing-calculator helpers for notebook 04 (CART deployment path)."""

import math

import numpy as np
import pandas as pd


def support_check(scenario, training_df):
    """Confirm the scenario's mg_category is known to training and its
    attendance lies inside that category's observed attendance range."""
    cat = scenario["mg_category"]
    att = float(scenario["attendance"])
    if cat not in training_df["mg_category"].astype(str).unique():
        return {"in_support": False, "reason": f"mg_category '{cat}' not in training data"}
    cat_att = training_df.loc[training_df["mg_category"] == cat, "attendance"]
    lo, hi = float(cat_att.min()), float(cat_att.max())
    if att < lo or att > hi:
        return {
            "in_support": False,
            "reason": (f"attendance {att:.0f} outside training range "
                       f"[{lo:.0f}, {hi:.0f}] for category '{cat}'"),
        }
    return {"in_support": True, "reason": ""}


def ratio_multipliers(actual, predicted, q_low=0.10, q_high=0.90):
    """Empirical low/expected/high multipliers from OOF holdout: percentiles of
    pred / actual on rows with actual > 0. Bands are empirical because the CART
    leaves carry no internal uncertainty; the 10/90 cut keeps the band wide
    enough to capture the 22–29% severe-misprediction rate documented in 02b
    without collapsing to the tails."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    pos = actual > 0
    ratio = predicted[pos] / actual[pos]
    return (float(np.quantile(ratio, q_low)),
            float(np.quantile(ratio, 0.50)),
            float(np.quantile(ratio, q_high)))


def predict_band(estimator, X_row, multipliers):
    """Point prediction + low/expected/high band by applying the empirical
    multipliers; negatives clamped to 0."""
    point = max(float(estimator.predict(X_row)[0]), 0.0)
    lo_m, ex_m, hi_m = multipliers
    return {
        "point": point,
        "low": max(point * lo_m, 0.0),
        "expected": max(point * ex_m, 0.0),
        "high": max(point * hi_m, 0.0),
    }


def staffing_from_ppr_band(ppr_band, attendance, target_workload_per_emt, planned_emts):
    """Map a banded PPR prediction to presentations, required EMTs (ceil
    presentations / target workload), and the planned-vs-required comparison."""
    out = {}
    for k in ("low", "expected", "high"):
        pres = ppr_band[k] * attendance / 10000.0
        emts = max(math.ceil(pres / target_workload_per_emt), 1)
        # high first-aid load = planned staffing would put workload above target
        per_planned = pres / max(planned_emts, 1)
        out[k] = {
            "presentations": pres,
            "required_emts": emts,
            "per_planned_emt": per_planned,
            "high_load_flag": per_planned > target_workload_per_emt,
        }
    return out


def transport_from_tthr_band(tthr_band, attendance, high_tthr_threshold):
    """Map a banded TTHR prediction to transport volume; flag elevated burden
    when TTHR is at or above the training-set 95th percentile (same threshold
    eda_helpers.compute_workload_ratios uses for High_TTHR)."""
    out = {}
    for k in ("low", "expected", "high"):
        vol = tthr_band[k] * attendance / 10000.0
        out[k] = {
            "transport_volume": vol,
            "elevated_flag": tthr_band[k] >= high_tthr_threshold,
        }
    return out


def band_flag_label(flags):
    """Compact label for a flag triple (low, expected, high)."""
    lo, ex, hi = flags
    if lo and ex and hi:
        return "all bands"
    if hi and not ex:
        return "pessimistic only"
    if ex and not lo:
        return "expected & pessimistic"
    if any((lo, ex, hi)):
        return "some bands"
    return "no"


def display_staffing_table(results_list):
    """Banded staffing table — PPR-derived EMT counts and TTHR-derived transport
    volume, with planned-vs-required and elevated-burden flags across bands."""
    rows = []
    for r in results_list:
        ppr_band = r["ppr_band"]
        tthr_band = r["tthr_band"]
        ppr_st = r["ppr_staffing"]
        tt = r["tthr_transport"]
        high_load = (ppr_st["low"]["high_load_flag"],
                     ppr_st["expected"]["high_load_flag"],
                     ppr_st["high"]["high_load_flag"])
        elev = (tt["low"]["elevated_flag"],
                tt["expected"]["elevated_flag"],
                tt["high"]["elevated_flag"])
        rows.append({
            "Scenario": r["name"],
            "In support?": "Yes" if r["support"]["in_support"] else "No",
            "PPR low/exp/high": f"{ppr_band['low']:.1f} / {ppr_band['expected']:.1f} / {ppr_band['high']:.1f}",
            "EMTs req l/e/h": f"{ppr_st['low']['required_emts']} / {ppr_st['expected']['required_emts']} / {ppr_st['high']['required_emts']}",
            "Planned EMTs": r["planned_emts"],
            "High first-aid load": band_flag_label(high_load),
            "TTHR l/e/h": f"{tthr_band['low']:.2f} / {tthr_band['expected']:.2f} / {tthr_band['high']:.2f}",
            "Transport vol l/e/h": f"{tt['low']['transport_volume']:.1f} / {tt['expected']['transport_volume']:.1f} / {tt['high']['transport_volume']:.1f}",
            "Elevated transport": band_flag_label(elev),
        })
    return pd.DataFrame(rows)
