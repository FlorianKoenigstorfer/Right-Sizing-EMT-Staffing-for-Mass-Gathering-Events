"""Every figure of the project, the single save_fig, and the OLS-assumption diagnostics."""

from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from scipy.stats import pearsonr
from sklearn.tree import plot_tree
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.helpers import FIG_DIR, N_BOOT

PALETTE = "tab10"
sns.set_theme(style="whitegrid", palette=PALETTE)

LABEL_MAP = {
    "PPR_per_10000": "Patient Presentation Rate per 10,000",
    "TTHR_per_10000": "Transport-to-Hospital Rate per 10,000",
    "Presentations_per_EMT": "Presentations per EMT",
    "Presentations_per_EMT_per_Day": "Presentations per EMT per Day",
}


def label(col):
    """LABEL_MAP entry, else title-cased snake_case."""
    return LABEL_MAP.get(col, col.replace("_", " ").title())


def save_fig(fig, relpath):
    """Save to FIG_DIR/relpath (e.g. 'eda/00_outliers.png'), creating the folder."""
    path = FIG_DIR / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)


def _subplot_grid(n_plots, n_cols, size_per_plot):
    """Subplot grid with unused axes hidden; returns (fig, flat axes)."""
    n_rows = ceil(n_plots / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(size_per_plot[0] * n_cols, size_per_plot[1] * n_rows))
    flat = np.atleast_1d(axes).ravel()
    for ax in flat[n_plots:]:
        ax.set_visible(False)
    return fig, flat


def _mean_ci95(df, by, col):
    """Group mean, std, count and the 95% CI half-width (1.96 * SE)."""
    g = df.groupby(by, observed=False)[col].agg(["mean", "std", "count"])
    g["ci95"] = 1.96 * g["std"] / np.sqrt(g["count"])
    return g


# === descriptive summaries (03) ===

def categorical_summary(df, categorical_cols):
    """Per categorical column: counts and percentages."""
    summaries = {}
    for col in categorical_cols:
        tbl = pd.DataFrame({"Count": df[col].value_counts(),
                            "Percentage": (df[col].value_counts(normalize=True) * 100).round(2)})
        tbl.index.name = col
        summaries[col] = tbl
    return summaries


def numeric_summary(df, numeric_cols):
    """Min / Q1 / Mean / Mode / Median / Q3 / Max / Std per numeric column."""
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        rows.append({"Variable": col, "Min": s.min(), "Q1": s.quantile(0.25), "Mean": s.mean(),
                     "Mode": s.mode().iloc[0], "Median": s.median(), "Q3": s.quantile(0.75),
                     "Max": s.max(), "Std": s.std()})
    return pd.DataFrame(rows).set_index("Variable")


def plot_categorical_distributions(df, categorical_cols):
    """Bar charts of category counts."""
    fig, axes = _subplot_grid(len(categorical_cols), 3, (5, 4))
    for ax, col in zip(axes, categorical_cols):
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color=sns.color_palette(PALETTE)[: len(counts)])
        ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
        ax.set_ylabel("Count", fontsize=10)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Categorical Variable Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_boxplot_grid(df, cols, n_cols, size_per_plot, title):
    """One boxplot per column on a grid."""
    fig, axes = _subplot_grid(len(cols), n_cols, size_per_plot)
    for ax, col in zip(axes, cols):
        sns.boxplot(y=df[col], ax=ax, color=sns.color_palette(PALETTE)[0], width=0.5)
        ax.set_title(label(col), fontsize=12, fontweight="bold")
        ax.set_ylabel(label(col), fontsize=11)
        ax.set_xlabel("")
        ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_correlation_heatmap(corr_matrix):
    """Annotated lower-triangle Pearson correlation heatmap."""
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, mask=np.triu(np.ones_like(corr_matrix, dtype=bool), k=1),
                cmap="coolwarm", center=0, annot=True, fmt=".2f", linewidths=0.5, ax=ax,
                square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Numeric feature correlations", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_target_correlations(corr_matrix, target_col):
    """Sorted horizontal bars of the numeric features' correlation with a target."""
    features = ["attendance", "n_days", "temp_max_C", "humidity_pct",
                "distance_hospital_km", "time_hospital_min"]
    corr = corr_matrix.loc[features, target_col].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, len(features) * 0.5)))
    ax.barh(corr.index, corr.values, color=["#d73027" if v < 0 else "#4575b4" for v in corr.values])
    ax.set_xlabel("Pearson Correlation", fontsize=11)
    ax.set_title(f"Numeric correlations with {target_col}", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


# === EDA (01) ===

def compute_workload_ratios(df):
    """Total presentations, per-EMT workload ratios, top-5% demand flags and workload quintiles."""
    df = df.copy()
    df["Total_Presentations"] = (df["PPR_per_10000"] * df["attendance"] / 10000).round().astype(int)
    df["Presentations_per_EMT"] = df["Total_Presentations"] / df["Num_EMTs"]
    df["Presentations_per_EMT_per_Day"] = df["Presentations_per_EMT"] / df["n_days"]
    df["High_PPR"] = df["PPR_per_10000"] >= df["PPR_per_10000"].quantile(0.95)
    df["High_TTHR"] = df["TTHR_per_10000"] >= df["TTHR_per_10000"].quantile(0.95)
    df["EMT_Workload_Quintile"] = pd.qcut(df["Presentations_per_EMT"], q=5, duplicates="drop")
    return df


def plot_scatter_regression(df, x_col, y_col, ax):
    """Scatter with a linear fit and the Pearson r / p annotation."""
    plot_df = df[[x_col, y_col]].dropna()
    x, y = plot_df[x_col].values, plot_df[y_col].values
    ax.scatter(x, y, alpha=0.4, s=20, color="#2171B5", edgecolor="none")
    slope, intercept = np.polyfit(x, y, 1)
    x_fit = np.linspace(np.min(x), np.max(x), 100)
    ax.plot(x_fit, slope * x_fit + intercept, color="black", linewidth=2)
    r_val, p_val = pearsonr(x, y)
    ax.text(0.03, 0.97, f"r = {r_val:.2f}\np = {p_val:.3g}", transform=ax.transAxes,
            ha="left", va="top", fontsize=10,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8})
    ax.set_xlabel(label(x_col), fontsize=11)
    ax.set_ylabel(label(y_col), fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.figure.tight_layout()


def plot_grouped_boxplot(df, var, groupby_col):
    """Boxplot of one numeric variable by group."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(data=df, x=groupby_col, y=var, ax=ax)
    ax.set_title(label(var), fontsize=12, fontweight="bold")
    ax.set_xlabel(label(groupby_col), fontsize=11)
    ax.set_ylabel(label(var), fontsize=11)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_bar_ci(df, target, var):
    """Mean of the target by group with 95% CI bars."""
    grp = _mean_ci95(df, var, target).dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(grp.index.astype(str), grp["mean"], yerr=grp["ci95"], capsize=4,
           color=sns.color_palette(PALETTE)[0])
    ax.set_xlabel(label(var))
    ax.set_ylabel(f"Mean {label(target)}")
    ax.set_title(f"Mean {label(target)} by {label(var)} (95% CI)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_violin_binary(df, numeric_vars, binary_col, title):
    """Split violins of numeric variables by a binary flag."""
    fig, axes = _subplot_grid(len(numeric_vars), 3, (5, 4))
    for ax, var in zip(axes, numeric_vars):
        tmp = df[[binary_col, var]].dropna().copy()
        tmp[binary_col] = tmp[binary_col].astype(bool)
        sns.violinplot(data=tmp, x=binary_col, y=var, hue=binary_col, split=True,
                       inner="quartile", ax=ax, legend=False)
        ax.set_title(label(var), fontsize=12, fontweight="bold")
        ax.set_xlabel(label(binary_col), fontsize=11)
        ax.set_ylabel(label(var), fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_workload_heatmaps(df):
    """Median presentations per EMT (total and per day), mg_category x indoor_outdoor."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, value_col in zip(axes, ["Presentations_per_EMT", "Presentations_per_EMT_per_Day"]):
        pivot = df.pivot_table(index="mg_category", columns="indoor_outdoor",
                               values=value_col, aggfunc="median")
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, ax=ax)
        ax.set_title(f"Median {label(value_col)}", fontsize=12, fontweight="bold")
        ax.set_xlabel(label("indoor_outdoor"), fontsize=11)
        ax.set_ylabel(label("mg_category"), fontsize=11)
    fig.tight_layout()
    return fig


def plot_workload_heatmap_stats(df, value_col, groupby_col):
    """Side-by-side min/median/max heatmaps by group; returns (fig, summary table)."""
    summary = df.groupby(groupby_col, observed=False)[value_col].agg(["min", "median", "max"])
    summary.columns = ["Min", "Median", "Max"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, stat, name in zip(axes, summary.columns, ["Minimum", "Median", "Maximum"]):
        sns.heatmap(summary[[stat]], annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, ax=ax)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(label(groupby_col), fontsize=11)
    fig.suptitle(f"{label(value_col)} by {label(groupby_col)}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig, summary


def plot_staffing_comparison(df, flag):
    """Mean Num_EMTs with 95% CI for flag=False vs flag=True."""
    stats_ = _mean_ci95(df, flag, "Num_EMTs")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([0, 1], stats_["mean"], yerr=stats_["ci95"], capsize=4,
           color=sns.color_palette(PALETTE)[:2])
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{flag}=False", f"{flag}=True"], rotation=20, ha="right")
    ax.set_title(label("Num_EMTs"), fontsize=12, fontweight="bold")
    ax.set_ylabel(f"Mean {label('Num_EMTs')}", fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(f"EMT staffing — {flag}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


def plot_tthr_quintiles(df):
    """Mean TTHR with 95% CI across the EMT-workload quintiles."""
    grouped = _mean_ci95(df, "EMT_Workload_Quintile", "TTHR_per_10000")
    ppe_mean = df.groupby("EMT_Workload_Quintile", observed=False)["Presentations_per_EMT"].mean()
    x = np.arange(len(grouped))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(x, grouped["mean"].values, yerr=grouped["ci95"].values, marker="o", linewidth=2,
                capsize=4, color=sns.color_palette(PALETTE)[0])
    ax.axhline(df["TTHR_per_10000"].mean(), linestyle="--", color="black", linewidth=1.5, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i + 1} ({v:.1f})" for i, v in enumerate(ppe_mean.values)])
    ax.set_title("Mean TTHR by EMT Workload Quintile (95% CI)", fontsize=13, fontweight="bold")
    ax.set_xlabel("EMT Workload Quintile (Mean Presentations per EMT)", fontsize=11)
    ax.set_ylabel(label("TTHR_per_10000"), fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# === CART (02, 02b) ===

def plot_cart(tree, X, title):
    """Top four levels of a fitted CART."""
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(tree, feature_names=list(X.columns), filled=True, rounded=True, fontsize=8,
              max_depth=4, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_cv_mse_heatmap(grid, name, fmt):
    """Mean CV MSE across the (minsplit, maxdepth) grid."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(grid.pivot(index="minsplit", columns="maxdepth", values="mean_cv_mse"),
                annot=True, fmt=fmt, cmap="viridis_r", linewidths=0.5, ax=ax)
    ax.set_title(f"{name} — mean CV MSE across (minsplit, maxdepth)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_importance(imp, title):
    """MDI vs permutation importance bars, sorted by MDI."""
    imp = imp.sort_values("mdi", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = np.arange(len(imp))
    ax.barh(y_pos - 0.2, imp["mdi"], height=0.4, label="MDI")
    ax.barh(y_pos + 0.2, imp["permutation_mean"], height=0.4, xerr=imp["permutation_std"],
            capsize=3, label="Permutation")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(imp["variable"])
    ax.set_xlabel("Importance")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_obs_vs_pred(y, pred, name, oof):
    """Observed vs predicted on linear and log axes with the +/-25% band."""
    lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
    suffix = " (OOF)" if oof else ""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, scale in zip(axes, ["linear", "log"]):
        ax.scatter(y, pred, alpha=0.4, s=15, edgecolor="none")
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5, label="y = x")
        ax.plot([lo, hi], [lo * 1.25, hi * 1.25], "r:", linewidth=1, label="+25%")
        ax.plot([lo, hi], [lo * 0.75, hi * 0.75], "r:", linewidth=1, label="-25%")
        ax.set_xlabel(f"Actual {name}")
        ax.set_ylabel(f"Predicted {name}{suffix}")
        ax.set_title(f"Observed vs {'OOF ' if oof else ''}predicted ({scale})", fontsize=12, fontweight="bold")
        ax.set_xscale(scale)
        ax.set_yscale(scale)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_ccp_path(path, alpha_min, alpha_1se, name):
    """CV-MSE (+/-1 SE) and leaf count along the ccp_alpha path."""
    fig, ax1 = plt.subplots(figsize=(10, 6))
    se = path["std_cv_mse"] / np.sqrt(path.attrs["n_splits"])
    ax1.plot(path.index, path["mean_cv_mse"], "o-", color="C0", label="mean CV MSE")
    ax1.fill_between(path.index, path["mean_cv_mse"] - se, path["mean_cv_mse"] + se,
                     alpha=0.2, color="C0", label="±1 SE")
    ax1.set_xscale("log")
    ax1.set_xlabel("ccp_alpha (log scale)")
    ax1.set_ylabel("Mean CV MSE", color="C0")
    ax1.tick_params(axis="y", labelcolor="C0")
    ax1.axvline(alpha_min, color="C2", linestyle="--", alpha=0.8, label=f"alpha_min={alpha_min:.3g}")
    ax1.axvline(alpha_1se, color="C3", linestyle="--", alpha=0.8, label=f"alpha_1se={alpha_1se:.3g}")
    ax2 = ax1.twinx()
    ax2.plot(path.index, path["n_leaves"], "s-", color="C1", alpha=0.5, label="n_leaves")
    ax2.set_ylabel("n_leaves", color="C1")
    ax2.tick_params(axis="y", labelcolor="C1")
    ax1.set_title(f"{name} — ccp_alpha cost-complexity path", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_bootstrap_stability(stab, tree, X, name):
    """Root-variable frequency, leaf-count histogram and per-event prediction spread."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    rc = stab["root_var_counts"].sort_values(ascending=True)
    axes[0].barh(rc.index, rc.values, color="C0")
    axes[0].set_xlabel(f"Times selected as root (of {N_BOOT})")
    axes[0].set_title("Root variable selection frequency", fontsize=11, fontweight="bold")
    axes[0].grid(True, axis="x", alpha=0.3)

    leaves = stab["leaf_counts"]
    axes[1].hist(leaves, bins=range(int(leaves.min()), int(leaves.max()) + 2),
                 color="C1", edgecolor="black", alpha=0.7)
    axes[1].axvline(tree.get_n_leaves(), color="k", linestyle="--",
                    label=f"full-data tree: {tree.get_n_leaves()}")
    axes[1].set_xlabel("Leaf count")
    axes[1].set_ylabel("Bootstrap iterations")
    axes[1].set_title("Leaf-count distribution", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    preds = stab["predictions"]
    iqr = preds.quantile(0.75, axis=1) - preds.quantile(0.25, axis=1)
    axes[2].scatter(tree.predict(X), iqr, alpha=0.4, s=15, edgecolor="none", color="C2")
    axes[2].set_xlabel("Full-data prediction")
    axes[2].set_ylabel("Bootstrap prediction IQR")
    axes[2].set_title("Per-event prediction spread", fontsize=11, fontweight="bold")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"{name} tree — bootstrap stability", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


# === PyCaret plots (03) ===

def save_pycaret_plots(model, prefix):
    """Save PyCaret's residuals / error / importance / learning-curve plots of the active session as {prefix}_*.png."""
    from pycaret.regression import plot_model
    out = FIG_DIR / "pycaret"
    out.mkdir(parents=True, exist_ok=True)
    for plot, pycaret_name, name in [("residuals", "Residuals", "residuals"),
                                     ("error", "Prediction Error", "prediction_error"),
                                     ("feature", "Feature Importance", "feature_importance"),
                                     ("learning", "Learning Curve", "learning_curve")]:
        plot_model(model, plot=plot, save=str(out))
        (out / f"{pycaret_name}.png").rename(out / f"{prefix}_{name}.png")
        plt.show()


# === OLS assumption diagnostics (03) ===

def _verdict(violated, body):
    return f"{'VIOLATED' if violated else 'PASSED'}: {body}"


def _test_multicollinearity(df, numeric_features, categorical_features):
    """VIF > 10 flags multicollinearity. Returns (vif_df, violated, max_vif, interpretation)."""
    encoded = pd.get_dummies(df[numeric_features + categorical_features], drop_first=True).astype(float)
    encoded = sm.add_constant(encoded)
    vif = [{"Feature": f, "VIF": round(variance_inflation_factor(encoded.values, list(encoded.columns).index(f)), 2)}
           for f in encoded.columns if f != "const"]
    vif_df = pd.DataFrame(vif).sort_values("VIF", ascending=False).reset_index(drop=True)
    max_vif = vif_df["VIF"].max()
    violated = bool(max_vif > 10)
    if violated:
        body = (f"Max VIF = {max_vif:.1f} (threshold = 10). "
                f"Features with VIF > 10: {vif_df.loc[vif_df['VIF'] > 10, 'Feature'].tolist()}")
    else:
        body = f"Max VIF = {max_vif:.1f} (threshold = 10). No severe multicollinearity."
    return vif_df, violated, max_vif, _verdict(violated, body)


def _test_linearity(df, features, target):
    """Ramsey RESET on a preliminary OLS fit. Returns (F, p, violated, interpretation, ols_model)."""
    X = sm.add_constant(pd.get_dummies(df[features], drop_first=True).astype(float)).values
    ols = sm.OLS(df[target].values, X).fit()
    reset = linear_reset(ols, power=2, use_f=True)
    f_stat, p_value = float(reset.fvalue), float(reset.pvalue)
    violated = bool(p_value < 0.05)
    verdict = "Significant non-linearity detected." if violated else "No significant non-linearity detected."
    return f_stat, p_value, violated, _verdict(violated, f"Ramsey RESET F = {f_stat:.2f}, p = {p_value:.4g}. {verdict}"), ols


def _test_residual_normality(residuals):
    """D'Agostino-Pearson if n > 5000, else Shapiro-Wilk. Returns (name, statistic, p, violated, interpretation)."""
    if len(residuals) > 5000:
        name, (statistic, p_value) = "D'Agostino-Pearson", stats.normaltest(residuals)
    else:
        name, (statistic, p_value) = "Shapiro-Wilk", stats.shapiro(residuals)
    statistic, p_value = float(statistic), float(p_value)
    violated = bool(p_value < 0.05)
    verdict = "Residuals are not normally distributed." if violated else "Residuals are approximately normal."
    return name, statistic, p_value, violated, _verdict(
        violated, f"{name} statistic = {statistic:.4f}, p = {p_value:.4g}. {verdict}")


def _test_homoscedasticity(ols):
    """Breusch-Pagan. Returns (LM, p, violated, interpretation)."""
    lm_stat, lm_p, _, _ = het_breuschpagan(np.asarray(ols.resid), np.asarray(ols.model.exog))
    violated = bool(lm_p < 0.05)
    verdict = "Heteroscedasticity detected." if violated else "No significant heteroscedasticity."
    return lm_stat, lm_p, violated, _verdict(violated, f"Breusch-Pagan LM = {lm_stat:.2f}, p = {lm_p:.4g}. {verdict}")


def run_assumption_tests(df, target, categorical_features, numeric_features):
    """VIF, Ramsey RESET, residual normality and Breusch-Pagan on a preliminary OLS fit, plus Q-Q and residual plots.

    Diagnostic only: tree ensembles are invariant to all four, so results never exclude a model.
    Returns the summary DataFrame.
    """
    rows = []

    _, vif_violated, max_vif, vif_interp = _test_multicollinearity(df, numeric_features, categorical_features)
    rows.append(("Multicollinearity (VIF)", max_vif, None, vif_violated, vif_interp))

    f_stat, p_val, lin_violated, lin_interp, ols = _test_linearity(df, categorical_features + numeric_features, target)
    rows.append(("Linearity (Ramsey RESET)", f_stat, p_val, lin_violated, lin_interp))

    residuals = np.asarray(ols.resid)
    fitted = np.asarray(ols.fittedvalues)

    name, norm_stat, norm_p, norm_violated, norm_interp = _test_residual_normality(residuals)
    rows.append((f"Residual Normality ({name})", norm_stat, norm_p, norm_violated, norm_interp))

    fig, ax = plt.subplots(figsize=(7, 6))
    sm.qqplot(residuals, line="45", ax=ax, alpha=0.5, markersize=3)
    ax.set_title(f"Q-Q Plot — {target}", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_fig(fig, f"pycaret/qq_plot_{target}.png")
    plt.show()
    plt.close(fig)

    lm_stat, lm_p, homo_violated, homo_interp = _test_homoscedasticity(ols)
    rows.append(("Homoscedasticity (Breusch-Pagan)", lm_stat, lm_p, homo_violated, homo_interp))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(fitted, residuals, alpha=0.4, s=15, edgecolor="none", color="#2171B5")
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Fitted Values", fontsize=11)
    ax.set_ylabel("Residuals", fontsize=11)
    ax.set_title(f"Residuals vs Fitted — {target}", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_fig(fig, f"pycaret/residuals_vs_fitted_{target}.png")
    plt.show()
    plt.close(fig)

    return pd.DataFrame(rows, columns=["Test", "Statistic", "p-value", "Violated", "Interpretation"])
