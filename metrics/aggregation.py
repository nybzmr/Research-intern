"""Aggregation, degradation, ranking, and stability-index calculations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.io import read_json


METRIC_COLUMNS = [
    "balanced_accuracy",
    "auroc",
    "f1",
    "precision",
    "recall",
    "auprc",
]


def collect_raw_metrics(raw_metrics_dir: str | Path) -> pd.DataFrame:
    """Collect per-run JSON metrics into one dataframe."""
    rows: list[dict[str, object]] = []
    for path in sorted(Path(raw_metrics_dir).glob("**/*.json")):
        rows.append(read_json(path))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def aggregate_metric_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, std, n, and confidence intervals by dataset/model/scarcity."""
    if metrics_df.empty:
        return pd.DataFrame()

    grouped = (
        metrics_df.groupby(["dataset", "model", "scarcity_fraction"], observed=True)[METRIC_COLUMNS]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    flattened_columns = []
    for column in grouped.columns:
        if isinstance(column, tuple):
            flattened_columns.append("_".join(str(part) for part in column if part))
        else:
            flattened_columns.append(str(column))
    grouped.columns = flattened_columns

    for metric in METRIC_COLUMNS:
        std_col = f"{metric}_std"
        n_col = f"{metric}_count"
        grouped[f"{metric}_ci95"] = 1.96 * grouped[std_col].fillna(0.0) / np.sqrt(
            grouped[n_col].clip(lower=1)
        )
    return grouped.sort_values(["dataset", "scarcity_fraction", "model"]).reset_index(drop=True)


def add_mean_std_strings(summary_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Create a compact mean +/- std table for one metric."""
    if summary_df.empty:
        return pd.DataFrame()
    output = summary_df[["dataset", "model", "scarcity_fraction"]].copy()
    output[f"{metric}_mean_std"] = summary_df.apply(
        lambda row: _mean_std_string(row[f"{metric}_mean"], row[f"{metric}_std"]),
        axis=1,
    )
    return output


def _mean_std_string(mean: float, std: float) -> str:
    if pd.isna(std):
        return f"{mean:.3f} +/- NA"
    return f"{mean:.3f} +/- {std:.3f}"


def compute_performance_drops(summary_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Compute absolute and relative drop from full training data."""
    if summary_df.empty:
        return pd.DataFrame()
    metric_mean = f"{metric}_mean"
    full = summary_df.loc[
        summary_df["scarcity_fraction"] == 1.0,
        ["dataset", "model", metric_mean],
    ].rename(columns={metric_mean: "full_data_performance"})
    merged = summary_df.merge(full, on=["dataset", "model"], how="left")
    merged["absolute_drop_from_full"] = merged["full_data_performance"] - merged[metric_mean]
    merged["relative_drop_from_full"] = merged["absolute_drop_from_full"] / merged[
        "full_data_performance"
    ].replace(0, np.nan)
    return merged[
        [
            "dataset",
            "model",
            "scarcity_fraction",
            metric_mean,
            "full_data_performance",
            "absolute_drop_from_full",
            "relative_drop_from_full",
        ]
    ].sort_values(["dataset", "scarcity_fraction", "model"]).reset_index(drop=True)


def compute_rankings(summary_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Rank models within each dataset and scarcity level."""
    if summary_df.empty:
        return pd.DataFrame()
    metric_mean = f"{metric}_mean"
    rankings = summary_df[["dataset", "model", "scarcity_fraction", metric_mean]].copy()
    rankings["rank"] = rankings.groupby(["dataset", "scarcity_fraction"])[metric_mean].rank(
        method="average",
        ascending=False,
    )
    return rankings.sort_values(["dataset", "scarcity_fraction", "rank"]).reset_index(drop=True)


def best_model_by_scarcity(summary_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Find the best model for each dataset and scarcity level."""
    rankings = compute_rankings(summary_df, metric)
    if rankings.empty:
        return rankings
    return rankings.loc[rankings["rank"] == 1.0].reset_index(drop=True)


def compute_stability_index(summary_df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute a transparent scarcity stability index.

    score = 0.50 * normalized AULC
          + 0.30 * (1 - relative drop from full to lowest scarcity)
          + 0.20 * (1 - mean seed std)

    All terms are on a 0-1 scale for balanced accuracy/AUROC-like metrics.
    Higher scores indicate stronger data-scarcity robustness.
    """
    if summary_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    metric_mean = f"{metric}_mean"
    metric_std = f"{metric}_std"
    rows: list[dict[str, object]] = []
    for (dataset, model), group in summary_df.groupby(["dataset", "model"], observed=True):
        ordered = group.sort_values("scarcity_fraction")
        fractions = ordered["scarcity_fraction"].to_numpy(dtype=float)
        values = ordered[metric_mean].to_numpy(dtype=float)
        if len(fractions) > 1:
            aulc = float(np.trapezoid(values, fractions) / (fractions.max() - fractions.min()))
        else:
            aulc = float(values[0])
        full_value = float(ordered.loc[ordered["scarcity_fraction"].idxmax(), metric_mean])
        low_value = float(ordered.loc[ordered["scarcity_fraction"].idxmin(), metric_mean])
        relative_drop = max(0.0, (full_value - low_value) / max(abs(full_value), 1e-12))
        mean_seed_std = float(ordered[metric_std].fillna(0.0).mean())
        score = 0.50 * aulc + 0.30 * (1.0 - relative_drop) + 0.20 * (1.0 - min(mean_seed_std, 1.0))
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "aulc": aulc,
                "full_data_performance": full_value,
                "lowest_data_performance": low_value,
                "relative_drop_lowest": relative_drop,
                "mean_seed_std": mean_seed_std,
                "stability_index": score,
            }
        )

    per_dataset = pd.DataFrame(rows).sort_values(
        ["dataset", "stability_index"],
        ascending=[True, False],
    )
    overall = (
        per_dataset.groupby("model", observed=True)[
            ["aulc", "relative_drop_lowest", "mean_seed_std", "stability_index"]
        ]
        .mean()
        .reset_index()
        .sort_values("stability_index", ascending=False)
    )
    overall["overall_rank"] = overall["stability_index"].rank(method="average", ascending=False)
    return per_dataset.reset_index(drop=True), overall.reset_index(drop=True)
