"""Figure generation for data scarcity robustness analyses."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/codex_matplotlib_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/codex_cache")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils.io import ensure_dir


PALETTE = {
    "logistic_regression": "#2b6cb0",
    "svm": "#319795",
    "random_forest": "#dd6b20",
    "xgboost": "#805ad5",
    "knn": "#c53030",
}


def set_plot_theme() -> None:
    """Set a readable publication-oriented plotting theme."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def plot_learning_curves(summary_df: pd.DataFrame, metric: str, figures_dir: str | Path) -> list[Path]:
    """Create one learning-curve plot per dataset."""
    set_plot_theme()
    output_dir = ensure_dir(figures_dir)
    paths: list[Path] = []
    metric_mean = f"{metric}_mean"
    metric_ci = f"{metric}_ci95"
    for dataset, dataset_df in summary_df.groupby("dataset", observed=True):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for model, model_df in dataset_df.groupby("model", observed=True):
            ordered = model_df.sort_values("scarcity_fraction")
            x = ordered["scarcity_fraction"] * 100
            y = ordered[metric_mean]
            yerr = ordered[metric_ci].fillna(0.0)
            ax.errorbar(
                x,
                y,
                yerr=yerr,
                marker="o",
                linewidth=2,
                capsize=3,
                label=model,
                color=PALETTE.get(model),
            )
        ax.set_title(f"{dataset}: performance under training-data scarcity")
        ax.set_xlabel("Training fraction (%)")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xticks(sorted((dataset_df["scarcity_fraction"] * 100).unique()))
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        path = output_dir / f"learning_curve_{dataset}_{metric}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_aggregate_drop(drops_df: pd.DataFrame, metric: str, figures_dir: str | Path) -> Path:
    """Plot mean performance drop from full data across datasets."""
    set_plot_theme()
    output_dir = ensure_dir(figures_dir)
    aggregate = (
        drops_df.groupby(["model", "scarcity_fraction"], observed=True)["absolute_drop_from_full"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.lineplot(
        data=aggregate,
        x="scarcity_fraction",
        y="absolute_drop_from_full",
        hue="model",
        marker="o",
        palette=PALETTE,
        ax=ax,
    )
    ax.set_title("Mean performance drop from full-data training")
    ax.set_xlabel("Training fraction")
    ax.set_ylabel(f"Drop in {metric.replace('_', ' ')}")
    ax.invert_xaxis()
    fig.tight_layout()
    path = output_dir / f"aggregate_drop_{metric}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_rank_stability(rankings_df: pd.DataFrame, figures_dir: str | Path) -> Path:
    """Plot average model rank at each scarcity level."""
    set_plot_theme()
    output_dir = ensure_dir(figures_dir)
    rank_grid = rankings_df.pivot_table(
        index="model",
        columns="scarcity_fraction",
        values="rank",
        aggfunc="mean",
    ).sort_index(axis=1, ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.heatmap(
        rank_grid,
        annot=True,
        fmt=".2f",
        cmap="viridis_r",
        linewidths=0.5,
        cbar_kws={"label": "Average rank (lower is better)"},
        ax=ax,
    )
    ax.set_title("Ranking stability across scarcity levels")
    ax.set_xlabel("Training fraction")
    ax.set_ylabel("Model")
    fig.tight_layout()
    path = output_dir / "ranking_stability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_seed_variability(metrics_df: pd.DataFrame, metric: str, figures_dir: str | Path) -> Path:
    """Show seed-to-seed variability across datasets."""
    set_plot_theme()
    output_dir = ensure_dir(figures_dir)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    plot_df = metrics_df.copy()
    plot_df["scarcity_percent"] = (plot_df["scarcity_fraction"] * 100).astype(int).astype(str)
    sns.boxplot(
        data=plot_df,
        x="scarcity_percent",
        y=metric,
        hue="model",
        palette=PALETTE,
        ax=ax,
        fliersize=2,
        linewidth=0.8,
    )
    ax.set_title("Seed variability across datasets")
    ax.set_xlabel("Training fraction (%)")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    path = output_dir / f"seed_variability_{metric}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_full_vs_low(summary_df: pd.DataFrame, metric: str, figures_dir: str | Path) -> Path:
    """Compare full-data and lowest-data behavior."""
    set_plot_theme()
    output_dir = ensure_dir(figures_dir)
    metric_mean = f"{metric}_mean"
    lowest_fraction = float(summary_df["scarcity_fraction"].min())
    subset = summary_df[summary_df["scarcity_fraction"].isin([1.0, lowest_fraction])].copy()
    subset["regime"] = subset["scarcity_fraction"].map(
        {1.0: "Full data", lowest_fraction: f"{lowest_fraction:.0%} data"}
    )
    aggregate = subset.groupby(["model", "regime"], observed=True)[metric_mean].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.barplot(
        data=aggregate,
        x="model",
        y=metric_mean,
        hue="regime",
        palette=["#4a5568", "#d69e2e"],
        ax=ax,
    )
    ax.set_title("Full-data vs low-data performance")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylim(0.0, 1.02)
    fig.tight_layout()
    path = output_dir / f"full_vs_low_{metric}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_stability_index(stability_df: pd.DataFrame, figures_dir: str | Path) -> Path:
    """Plot final cross-dataset stability index."""
    set_plot_theme()
    output_dir = ensure_dir(figures_dir)
    ordered = stability_df.sort_values("stability_index", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sns.barplot(
        data=ordered,
        x="stability_index",
        y="model",
        hue="model",
        palette=PALETTE,
        legend=False,
        ax=ax,
    )
    ax.set_title("Scarcity stability index by model")
    ax.set_xlabel("Stability index (higher is better)")
    ax.set_ylabel("Model")
    ax.set_xlim(0.0, max(1.0, float(ordered["stability_index"].max()) * 1.05))
    fig.tight_layout()
    path = output_dir / "stability_index_summary.png"
    fig.savefig(path)
    plt.close(fig)
    return path
