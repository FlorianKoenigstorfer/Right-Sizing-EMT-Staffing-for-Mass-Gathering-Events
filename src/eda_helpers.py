"""Self-contained EDA helper functions for workload analysis."""

from __future__ import annotations

import os
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr

PALETTE = "tab10"
FIGURES_DIR = "../figures/eda/"

sns.set_theme(style="whitegrid", palette=PALETTE)

LABEL_MAP = {
    "PPR_per_10000": "Patient Presentation Rate per 10,000",
    "TTHR_per_10000": "Transport-to-Hospital Rate per 10,000",
    "Presentations_per_EMT": "Presentations per EMT",
    "Presentations_per_EMT_per_Day": "Presentations per EMT per Day",
}


def label(col: str) -> str:
    """Check LABEL_MAP first; fall back to title-cased snake_case."""
    return LABEL_MAP.get(col, col.replace("_", " ").title())


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and percentages for columns with missing data."""
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df)) * 100
    summary = pd.DataFrame(
        {
            "Column": missing_count.index,
            "Missing_Count": missing_count.values,
            "Missing_Pct": missing_pct.values,
        }
    )
    summary = summary[summary["Missing_Count"] > 0].copy()
    return summary.sort_values("Missing_Pct", ascending=False).reset_index(drop=True)


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Detect IQR-based outliers for each numeric column and return summary metrics."""
    numeric_df = df.select_dtypes(include=[np.number])
    rows = []
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        outlier_count = int(outlier_mask.sum())
        pct_outliers = (outlier_count / len(series)) * 100
        rows.append(
            {
                "Column": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Lower_Bound": lower,
                "Upper_Bound": upper,
                "Outlier_Count": outlier_count,
                "Pct_Outliers": pct_outliers,
            }
        )

    outlier_df = pd.DataFrame(rows)
    return outlier_df.sort_values("Outlier_Count", ascending=False).reset_index(drop=True)


def plot_boxplot_grid(
    df: pd.DataFrame,
    cols: list[str],
    n_cols: int = 6,
    figsize_per_plot: tuple[float, float] = (3, 4),
    title: str = "",
) -> plt.Figure:
    """Plot a grid of individual boxplots for selected columns and return the figure."""
    n_plots = len(cols)
    n_rows = ceil(n_plots / n_cols) if n_cols > 0 else 1
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(figsize_per_plot[0] * n_cols, figsize_per_plot[1] * n_rows),
    )
    axes = np.atleast_1d(axes).ravel()

    for i, col in enumerate(cols):
        sns.boxplot(y=df[col], ax=axes[i], color=sns.color_palette(PALETTE)[0], width=0.5)
        axes[i].set_title(label(col), fontsize=12, fontweight="bold")
        axes[i].set_ylabel(label(col), fontsize=11)
        axes[i].set_xlabel("")
        axes[i].grid(True, alpha=0.3)

    for j in range(n_plots, len(axes)):
        axes[j].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()
    return fig


def save_fig(fig: plt.Figure, filename: str, figures_dir: str = FIGURES_DIR) -> None:
    """Save a matplotlib figure to disk and create target directory if needed."""
    os.makedirs(figures_dir, exist_ok=True)
    fig.savefig(os.path.join(figures_dir, filename), bbox_inches="tight", dpi=150)


def plot_scatter_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    ax: plt.Axes,
    color: str = "#2171B5",
) -> None:
    """Plot scatter with linear regression line and annotate Pearson correlation."""
    plot_df = df[[x_col, y_col]].dropna()
    x = plot_df[x_col].values
    y = plot_df[y_col].values

    ax.scatter(x, y, alpha=0.4, s=20, color=color, edgecolor="none")
    slope, intercept = np.polyfit(x, y, 1)
    x_fit = np.linspace(np.min(x), np.max(x), 100)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, color="black", linewidth=2)
    r_val, p_val = pearsonr(x, y)
    ax.text(
        0.03,
        0.97,
        f"r = {r_val:.2f}\np = {p_val:.3g}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )

    ax.set_xlabel(label(x_col), fontsize=11)
    ax.set_ylabel(label(y_col), fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.figure.tight_layout()


def plot_grouped_boxplots(
    df: pd.DataFrame,
    numeric_vars: list[str],
    groupby_col: str,
    figsize_per_plot: tuple[float, float] = (5, 4),
    title_prefix: str = "",
    n_cols: int | None = None,
) -> plt.Figure:
    """Plot grouped boxplots for multiple numeric variables in one figure."""
    if n_cols is None:
        n_cols = min(len(numeric_vars), 4)
    n_rows = ceil(len(numeric_vars) / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(figsize_per_plot[0] * n_cols, figsize_per_plot[1] * n_rows),
    )
    axes = np.atleast_1d(axes).ravel()

    for i, var in enumerate(numeric_vars):
        sns.boxplot(data=df, x=groupby_col, y=var, ax=axes[i])
        _subplot_title = (
            f"{title_prefix}: {label(var)}" if title_prefix else label(var)
        )
        axes[i].set_title(_subplot_title, fontsize=12, fontweight="bold")
        axes[i].set_xlabel(label(groupby_col), fontsize=11)
        axes[i].set_ylabel(label(var), fontsize=11)
        axes[i].tick_params(axis="x", rotation=25)
        axes[i].grid(True, alpha=0.3)

    for j in range(len(numeric_vars), len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return fig


def plot_violin_binary(
    df: pd.DataFrame,
    numeric_vars: list[str],
    binary_col: str,
    n_cols: int = 3,
    figsize_per_plot: tuple[float, float] = (5, 4),
    title: str = "",
) -> plt.Figure:
    """Plot split violin plots for numeric variables by a binary grouping variable."""
    n_plots = len(numeric_vars)
    n_rows = ceil(n_plots / n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(figsize_per_plot[0] * n_cols, figsize_per_plot[1] * n_rows),
    )
    axes = np.atleast_1d(axes).ravel()

    for i, var in enumerate(numeric_vars):
        tmp = df[[binary_col, var]].dropna().copy()
        tmp[binary_col] = tmp[binary_col].astype(bool)
        sns.violinplot(
            data=tmp,
            x=binary_col,
            y=var,
            hue=binary_col,
            split=True,
            inner="quartile",
            ax=axes[i],
            legend=False,
        )
        axes[i].set_title(label(var), fontsize=12, fontweight="bold")
        axes[i].set_xlabel(label(binary_col), fontsize=11)
        axes[i].set_ylabel(label(var), fontsize=11)
        axes[i].grid(True, axis="y", alpha=0.3)

    for j in range(n_plots, len(axes)):
        axes[j].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    else:
        fig.tight_layout()
    return fig


def plot_missing_values(
    missing_summary: pd.DataFrame, figsize: tuple[float, float] = (12, 5)
) -> plt.Figure:
    """Plot a horizontal bar chart of missing percentages by column."""
    fig, ax = plt.subplots(figsize=figsize)
    plot_df = missing_summary.sort_values("Missing_Pct", ascending=True)
    ax.barh(plot_df["Column"], plot_df["Missing_Pct"], color=sns.color_palette(PALETTE)[0])
    ax.set_xlabel("Missing Percentage (%)", fontsize=11)
    ax.set_ylabel("Column", fontsize=11)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def compute_workload_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Total_Presentations, per-EMT workload ratios, and high-demand flags."""
    df = df.copy()
    df["Total_Presentations"] = (
        (df["PPR_per_10000"] * df["attendance"] / 10000).round().astype(int)
    )
    df["Presentations_per_EMT"] = np.where(
        df["Num_EMTs"] != 0, df["Total_Presentations"] / df["Num_EMTs"], np.nan
    )
    df["Presentations_per_EMT_per_Day"] = np.where(
        df["n_days"] != 0, df["Presentations_per_EMT"] / df["n_days"], np.nan
    )
    df["High_PPR"] = df["PPR_per_10000"] >= df["PPR_per_10000"].quantile(0.95)
    df["High_TTHR"] = df["TTHR_per_10000"] >= df["TTHR_per_10000"].quantile(0.95)
    df["EMT_Workload_Quintile"] = pd.qcut(
        df["Presentations_per_EMT"], q=5, duplicates="drop"
    )
    return df


def plot_workload_heatmap(
    df: pd.DataFrame,
    value_col: str,
    index_col: str,
    column_col: str,
    title: str,
    ax: plt.Axes,
) -> plt.Axes:
    """Plot a median-value workload heatmap from pivoted event/group data."""
    pivot_df = df.pivot_table(
        index=index_col, columns=column_col, values=value_col, aggfunc="median"
    )
    sns.heatmap(pivot_df, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(label(column_col), fontsize=11)
    ax.set_ylabel(label(index_col), fontsize=11)
    ax.figure.tight_layout()
    return ax


def plot_staffing_comparison_binary(
    df: pd.DataFrame,
    staffing_vars: list[str],
    binary_col: str,
    label_true: str,
    label_false: str,
    title: str,
    figsize: tuple[float, float] = (14, 5),
) -> plt.Figure:
    """Compare staffing means with 95% CIs between True/False binary groups."""
    fig, axes = plt.subplots(1, len(staffing_vars), figsize=figsize)
    axes = np.atleast_1d(axes)

    for i, var in enumerate(staffing_vars):
        group_stats = (
            df.groupby(binary_col)[var]
            .agg(["mean", "std", "count"])
            .rename(columns={"mean": "Mean", "std": "Std", "count": "Count"})
        )
        for group_value in [False, True]:
            if group_value not in group_stats.index:
                group_stats.loc[group_value] = [np.nan, np.nan, np.nan]
        group_stats = group_stats.sort_index()
        ci95 = 1.96 * (group_stats["Std"] / np.sqrt(group_stats["Count"]))

        x = np.array([0, 1], dtype=float)
        heights = [group_stats.loc[False, "Mean"], group_stats.loc[True, "Mean"]]
        errors = [ci95.loc[False], ci95.loc[True]]
        axes[i].bar(
            x,
            heights,
            yerr=errors,
            capsize=4,
            color=[sns.color_palette(PALETTE)[0], sns.color_palette(PALETTE)[1]],
        )
        axes[i].set_xticks(x)
        axes[i].set_xticklabels([label_false, label_true], rotation=20, ha="right")
        axes[i].set_title(label(var), fontsize=12, fontweight="bold")
        axes[i].set_ylabel(f"Mean {label(var)}", fontsize=11)
        axes[i].grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


def plot_tthr_quintiles(
    df: pd.DataFrame,
    quintile_col: str,
    tthr_col: str,
    title: str,
    figsize: tuple[float, float] = (10, 5),
) -> plt.Figure:
    """Plot mean TTHR with 95% CIs across workload quintiles."""
    grouped = df.groupby(quintile_col, observed=False).agg(
        tthr_mean=(tthr_col, "mean"),
        tthr_std=(tthr_col, "std"),
        tthr_count=(tthr_col, "count"),
        ppe_mean=("Presentations_per_EMT", "mean"),
    )
    grouped["ci95"] = 1.96 * (grouped["tthr_std"] / np.sqrt(grouped["tthr_count"]))
    grouped = grouped.reset_index()

    x = np.arange(len(grouped))
    labels = [f"Q{i + 1} ({v:.1f})" for i, v in enumerate(grouped["ppe_mean"].values)]

    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(
        x,
        grouped["tthr_mean"].values,
        yerr=grouped["ci95"].values,
        marker="o",
        linewidth=2,
        capsize=4,
        color=sns.color_palette(PALETTE)[0],
    )
    ax.axhline(df[tthr_col].mean(), linestyle="--", color="black", linewidth=1.5, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("EMT Workload Quintile (Mean Presentations per EMT)", fontsize=11)
    ax.set_ylabel(label(tthr_col), fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_workload_heatmap_stats(
    df: pd.DataFrame,
    value_col: str,
    groupby_col: str,
    title: str,
    figsize: tuple[float, float] = (18, 5),
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot side-by-side min/median/max heatmaps and return summary table."""
    summary_df = df.groupby(groupby_col, observed=False)[value_col].agg(["min", "median", "max"])
    summary_df.columns = ["Min", "Median", "Max"]

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    title_map = {"Min": "Minimum", "Median": "Median", "Max": "Maximum"}
    for ax, stat in zip(axes, ["Min", "Median", "Max"]):
        heat_df = summary_df[[stat]]
        sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, ax=ax)
        ax.set_title(title_map[stat], fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(label(groupby_col), fontsize=11)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig, summary_df
