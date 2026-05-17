"""Prediction helper functions for EMS mass-gatherings model training.

All function definitions used by notebook 02 live here.
The notebook contains only imports, calls, assignments, and display statements.
"""

from __future__ import annotations

import os
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor

PALETTE = "tab10"

sns.set_theme(style="whitegrid", palette=PALETTE)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def save_fig(fig: plt.Figure, filename: str, directory: str) -> None:
    """Save a matplotlib figure to disk, creating the directory if needed."""
    os.makedirs(directory, exist_ok=True)
    fig.savefig(os.path.join(directory, filename), bbox_inches="tight", dpi=150)


def _subplot_grid(
    n_plots: int,
    n_cols: int,
    size_per_plot: tuple[float, float],
) -> tuple[plt.Figure, np.ndarray]:
    """Create a subplot grid, hide unused axes, and return (fig, flat_axes)."""
    n_rows = ceil(n_plots / n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(size_per_plot[0] * n_cols, size_per_plot[1] * n_rows),
    )
    flat = np.atleast_1d(axes).ravel()
    for j in range(n_plots, len(flat)):
        flat[j].set_visible(False)
    return fig, flat


# ---------------------------------------------------------------------------
# Section 1 — Descriptive summaries and plots
# ---------------------------------------------------------------------------

def categorical_summary(
    df: pd.DataFrame,
    categorical_cols: list[str],
) -> dict[str, pd.DataFrame]:
    """Return a dict mapping each categorical column to a value-count + percentage table."""
    summaries: dict[str, pd.DataFrame] = {}
    for col in categorical_cols:
        counts = df[col].value_counts()
        pcts = df[col].value_counts(normalize=True) * 100
        tbl = pd.DataFrame({"Count": counts, "Percentage": pcts.round(2)})
        tbl.index.name = col
        summaries[col] = tbl
    return summaries


def numeric_summary(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Return Min / Q1 / Mean / Mode / Median / Q3 / Max / Std for each numeric column."""
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        mode_val = s.mode().iloc[0]
        rows.append(
            {
                "Variable": col,
                "Min": s.min(),
                "Q1": s.quantile(0.25),
                "Mean": s.mean(),
                "Mode": mode_val,
                "Median": s.median(),
                "Q3": s.quantile(0.75),
                "Max": s.max(),
                "Std": s.std(),
            }
        )
    return pd.DataFrame(rows).set_index("Variable")


def plot_categorical_distributions(
    df: pd.DataFrame,
    categorical_cols: list[str],
    figsize_per_plot: tuple[float, float] = (5, 4),
    save_path: str = None,
) -> plt.Figure:
    """Bar-chart subplots showing category counts for each categorical variable."""
    n_cols_grid = min(len(categorical_cols), 3)
    fig, axes = _subplot_grid(len(categorical_cols), n_cols_grid, figsize_per_plot)

    for i, col in enumerate(categorical_cols):
        counts = df[col].value_counts().sort_index()
        axes[i].bar(
            counts.index.astype(str),
            counts.values,
            color=sns.color_palette(PALETTE)[: len(counts)],
        )
        axes[i].set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
        axes[i].set_ylabel("Count", fontsize=10)
        axes[i].tick_params(axis="x", rotation=30)
        axes[i].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Categorical Variable Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        save_fig(fig, os.path.basename(save_path), os.path.dirname(save_path))
    return fig


def plot_numeric_boxplots(
    df: pd.DataFrame,
    numeric_cols: list[str],
    figsize_per_plot: tuple[float, float] = (4, 4),
    save_path: str = None,
) -> plt.Figure:
    """Boxplot subplots for each numeric variable."""
    n_cols_grid = min(len(numeric_cols), 5)
    fig, axes = _subplot_grid(len(numeric_cols), n_cols_grid, figsize_per_plot)

    for i, col in enumerate(numeric_cols):
        sns.boxplot(y=df[col], ax=axes[i], color=sns.color_palette(PALETTE)[0], width=0.5)
        axes[i].set_title(col.replace("_", " ").title(), fontsize=11, fontweight="bold")
        axes[i].set_ylabel("")
        axes[i].grid(True, alpha=0.3)

    fig.suptitle("Numeric Variable Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        save_fig(fig, os.path.basename(save_path), os.path.dirname(save_path))
    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Correlation Matrix",
    figsize: tuple[float, float] = (12, 10),
    save_path: str = None,
) -> plt.Figure:
    """Annotated Pearson correlation heatmap with lower-triangle mask."""
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    if save_path:
        save_fig(fig, os.path.basename(save_path), os.path.dirname(save_path))
    return fig


def plot_target_correlations(
    corr_matrix: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    title: str = "Feature Correlations with Target",
    save_path: str = None,
) -> plt.Figure:
    """Sorted horizontal bar chart of feature correlations with a target."""
    target_corr = corr_matrix.loc[feature_cols, target_col].sort_values()
    colors = ["#d73027" if v < 0 else "#4575b4" for v in target_corr.values]

    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_cols) * 0.5)))
    ax.barh(target_corr.index, target_corr.values, color=colors)
    ax.set_xlabel("Pearson Correlation", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    if save_path:
        save_fig(fig, os.path.basename(save_path), os.path.dirname(save_path))
    return fig


# ---------------------------------------------------------------------------
# Section 2 — Assumption tests (internal — not part of the public API)
# ---------------------------------------------------------------------------

def _format_test_result(violated: bool, body: str) -> str:
    """Prepend VIOLATED/PASSED to a test result body string."""
    return f"{'VIOLATED' if violated else 'PASSED'}: {body}"


def _make_result(
    test: str,
    statistic: float,
    p_value: float | None,
    violated: bool,
    interpretation: str,
    **extra,
) -> dict:
    """Build a standard result dict for a single assumption test."""
    d = {
        "test": test,
        "statistic": statistic,
        "p_value": p_value,
        "violated": violated,
        "interpretation": interpretation,
    }
    d.update(extra)
    return d


def _test_multicollinearity(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, bool, float, str]:
    """Test multicollinearity via VIF. Returns (vif_df, violated, max_vif, interpretation)."""
    threshold = 10
    df_encoded = pd.get_dummies(
        df[numeric_features + categorical_features], drop_first=True
    ).astype(float)
    df_encoded = sm.add_constant(df_encoded)

    feature_names = [c for c in df_encoded.columns if c != "const"]
    vif_data = []
    for feat in feature_names:
        col_idx = list(df_encoded.columns).index(feat)
        vif_val = variance_inflation_factor(df_encoded.values, col_idx)
        vif_data.append({"Feature": feat, "VIF": round(vif_val, 2)})

    vif_df = pd.DataFrame(vif_data).sort_values("VIF", ascending=False).reset_index(drop=True)
    max_vif = vif_df["VIF"].max()
    violated = bool(max_vif > threshold)

    if violated:
        offending = vif_df.loc[vif_df["VIF"] > threshold, "Feature"].tolist()
        body = (
            f"Max VIF = {max_vif:.1f} (threshold = {threshold}). "
            f"Features with VIF > {threshold}: {offending}"
        )
    else:
        body = f"Max VIF = {max_vif:.1f} (threshold = {threshold}). No severe multicollinearity."
    return vif_df, violated, max_vif, _format_test_result(violated, body)


def _test_linearity(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    categorical_features: list[str],
) -> tuple[float, float, bool, str, object]:
    """Test linearity via Ramsey RESET. Returns (f_stat, p_value, violated, interpretation, ols_model)."""
    df_model = df[features + [target]].copy()
    df_encoded = pd.get_dummies(df_model[features], drop_first=True).astype(float)
    X = sm.add_constant(df_encoded).values
    y = df_model[target].values

    ols_model = sm.OLS(y, X).fit()
    reset_test = linear_reset(ols_model, power=2, use_f=True)

    f_stat = float(reset_test.fvalue)
    p_value = float(reset_test.pvalue)
    violated = bool(p_value < 0.05)

    if violated:
        body = f"Ramsey RESET F = {f_stat:.2f}, p = {p_value:.4g}. Significant non-linearity detected."
    else:
        body = f"Ramsey RESET F = {f_stat:.2f}, p = {p_value:.4g}. No significant non-linearity detected."
    return f_stat, p_value, violated, _format_test_result(violated, body), ols_model


def _test_residual_normality(
    residuals: np.ndarray,
) -> tuple[str, float, float, bool, str]:
    """Test normality of OLS residuals (D'Agostino-Pearson if n > 5000, else Shapiro-Wilk).

    Returns (test_name, statistic, p_value, violated, interpretation).
    """
    n = len(residuals)
    if n > 5000:
        test_name = "D'Agostino-Pearson"
        statistic, p_value = stats.normaltest(residuals)
    else:
        test_name = "Shapiro-Wilk"
        statistic, p_value = stats.shapiro(residuals)

    statistic = float(statistic)
    p_value = float(p_value)
    violated = bool(p_value < 0.05)

    if violated:
        body = f"{test_name} statistic = {statistic:.4f}, p = {p_value:.4g}. Residuals are not normally distributed."
    else:
        body = f"{test_name} statistic = {statistic:.4f}, p = {p_value:.4g}. Residuals are approximately normal."
    return test_name, statistic, p_value, violated, _format_test_result(violated, body)


def _test_homoscedasticity(
    ols_model,
) -> tuple[float, float, float, float, bool, str]:
    """Test homoscedasticity via Breusch-Pagan.

    Returns (lm_stat, lm_pvalue, f_stat, f_pvalue, violated, interpretation).
    """
    resid = np.asarray(ols_model.resid)
    exog = np.asarray(ols_model.model.exog)
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_breuschpagan(resid, exog)

    violated = bool(lm_pvalue < 0.05)
    if violated:
        body = f"Breusch-Pagan LM = {lm_stat:.2f}, p = {lm_pvalue:.4g}. Heteroscedasticity detected."
    else:
        body = f"Breusch-Pagan LM = {lm_stat:.2f}, p = {lm_pvalue:.4g}. No significant heteroscedasticity."
    return lm_stat, lm_pvalue, f_stat, f_pvalue, violated, _format_test_result(violated, body)


def _plot_qq_residuals(
    residuals: np.ndarray,
    title: str = "Q-Q Plot of Residuals",
    save_path: str | None = None,
) -> plt.Figure:
    """Q-Q plot for OLS residuals against a theoretical normal distribution."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sm.qqplot(residuals, line="45", ax=ax, alpha=0.5, markersize=3)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        save_fig(fig, os.path.basename(save_path), os.path.dirname(save_path))
    return fig


def _plot_residuals_vs_fitted(
    fitted: np.ndarray,
    residuals: np.ndarray,
    title: str = "Residuals vs Fitted Values",
    save_path: str | None = None,
) -> plt.Figure:
    """Scatter plot of residuals against fitted values with a zero reference line."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(fitted, residuals, alpha=0.4, s=15, edgecolor="none", color="#2171B5")
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Fitted Values", fontsize=11)
    ax.set_ylabel("Residuals", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        save_fig(fig, os.path.basename(save_path), os.path.dirname(save_path))
    return fig


# ---------------------------------------------------------------------------
# Section 2 — Master orchestrator
# ---------------------------------------------------------------------------

def run_assumption_tests(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    categorical_features: list[str],
    numeric_features: list[str],
    figures_dir: str,
    target_label: str = "target",
) -> tuple[dict, pd.DataFrame]:
    """Run OLS-validity diagnostics on a preliminary linear fit.

    Computes VIF (multicollinearity), Ramsey RESET (linearity), Shapiro-Wilk
    or D'Agostino-Pearson (residual normality), and Breusch-Pagan
    (homoscedasticity). These tests apply to linear models; tree-based
    ensembles are invariant to all four and can be trained regardless of the
    outcome. Results are reported for interpretation only — they do not
    drive model exclusion.

    Returns (results_dict, summary_df).
    """
    os.makedirs(figures_dir, exist_ok=True)
    results: dict[str, dict] = {}

    # Test 1 — Multicollinearity (VIF)
    vif_df, vif_violated, max_vif, vif_interp = _test_multicollinearity(
        df, numeric_features, categorical_features
    )
    results["vif"] = _make_result(
        "Multicollinearity (VIF)", max_vif, None, vif_violated, vif_interp, detail=vif_df
    )

    # Test 2 — Linearity (Ramsey RESET)
    f_stat, p_val, lin_violated, lin_interp, ols_model = _test_linearity(
        df, features, target, categorical_features
    )
    results["linearity"] = _make_result(
        "Linearity (Ramsey RESET)", f_stat, p_val, lin_violated, lin_interp
    )

    residuals = np.asarray(ols_model.resid)
    fitted = np.asarray(ols_model.fittedvalues)

    # Test 3 — Normality of Residuals
    test_name, norm_stat, norm_p, norm_violated, norm_interp = _test_residual_normality(
        residuals
    )
    results["normality"] = _make_result(
        f"Residual Normality ({test_name})", norm_stat, norm_p, norm_violated, norm_interp
    )

    fig_qq = _plot_qq_residuals(
        residuals,
        title=f"Q-Q Plot \u2014 {target_label}",
        save_path=os.path.join(figures_dir, f"qq_plot_{target_label}.png"),
    )
    plt.show()
    plt.close(fig_qq)

    # Test 4 — Homoscedasticity (Breusch-Pagan)
    lm_stat, lm_p, bp_f, bp_fp, homo_violated, homo_interp = _test_homoscedasticity(
        ols_model
    )
    results["homoscedasticity"] = _make_result(
        "Homoscedasticity (Breusch-Pagan)", lm_stat, lm_p, homo_violated, homo_interp
    )

    fig_resid = _plot_residuals_vs_fitted(
        fitted,
        residuals,
        title=f"Residuals vs Fitted \u2014 {target_label}",
        save_path=os.path.join(figures_dir, f"residuals_vs_fitted_{target_label}.png"),
    )
    plt.show()
    plt.close(fig_resid)

    summary_rows = [
        {
            "Test": res["test"],
            "Statistic": res["statistic"],
            "p-value": res["p_value"],
            "Violated": res["violated"],
            "Interpretation": res["interpretation"],
        }
        for res in results.values()
    ]
    summary_df = pd.DataFrame(summary_rows)

    return results, summary_df
