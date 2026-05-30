"""Markdown report generation for completed experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from utils.io import ensure_dir


def write_markdown_report(
    config: dict[str, Any],
    summary_df: pd.DataFrame,
    best_df: pd.DataFrame,
    stability_overall_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    report_path: str | Path,
    metric: str,
) -> None:
    """Write a concise report-ready Markdown results summary."""
    output_path = Path(report_path)
    ensure_dir(output_path.parent)

    datasets = config["data"]["datasets"]
    models = list(config["models"].keys())
    fractions = config["experiment"]["scarcity_fractions"]

    best_overall_model = ""
    if not stability_overall_df.empty:
        best_overall_model = str(stability_overall_df.iloc[0]["model"])

    lines: list[str] = []
    lines.append("# Results Summary: Tabular Model Robustness under Data Scarcity")
    lines.append("")
    lines.append("## Experimental Setup")
    lines.append("")
    lines.append("Datasets:")
    for dataset in datasets:
        cap = dataset.get("max_rows")
        cap_text = f" capped at {cap} rows" if cap else ""
        lines.append(f"- `{dataset['id']}`: {dataset.get('description', '')}{cap_text}")
    lines.append("")
    lines.append("Models:")
    for model in models:
        lines.append(f"- `{model}`")
    lines.append("")
    lines.append(f"Scarcity levels: {', '.join(f'{float(frac):.0%}' for frac in fractions)}")
    lines.append(f"Primary metric: `{metric}`")
    lines.append("")
    lines.append("## Best Model at Each Scarcity Level")
    lines.append("")
    if best_df.empty:
        lines.append("No completed result rows were available.")
    else:
        best_table = best_df[["dataset", "scarcity_fraction", "model", f"{metric}_mean"]].copy()
        best_table["scarcity_fraction"] = best_table["scarcity_fraction"].map(lambda value: f"{value:.0%}")
        lines.append(best_table.to_markdown(index=False))
    lines.append("")
    lines.append("## Stability Index")
    lines.append("")
    lines.append(
        "The stability index combines normalized area under the scarcity learning curve "
        "(50%), resistance to low-data degradation (30%), and low seed variance (20%). "
        "Higher values indicate stronger robustness under data scarcity."
    )
    lines.append("")
    if stability_overall_df.empty:
        lines.append("No stability scores were available.")
    else:
        stability_table = stability_overall_df[
            ["overall_rank", "model", "aulc", "relative_drop_lowest", "mean_seed_std", "stability_index"]
        ].copy()
        lines.append(stability_table.to_markdown(index=False, floatfmt=".3f"))
    lines.append("")
    lines.append("## Pairwise Model Comparisons")
    lines.append("")
    if pairwise_df.empty:
        lines.append("No pairwise tests were available.")
    else:
        compact_pairwise = pairwise_df.head(10).copy()
        lines.append(compact_pairwise.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    lines.append("## Key Takeaways")
    lines.append("")
    if summary_df.empty or stability_overall_df.empty:
        lines.append("- Run the experiment command to populate the results tables and figures.")
    else:
        lines.extend(_make_takeaways(summary_df, stability_overall_df, metric, best_overall_model))
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _make_takeaways(
    summary_df: pd.DataFrame,
    stability_overall_df: pd.DataFrame,
    metric: str,
    best_overall_model: str,
) -> list[str]:
    metric_mean = f"{metric}_mean"
    lowest_fraction = float(summary_df["scarcity_fraction"].min())
    full_df = summary_df[summary_df["scarcity_fraction"] == 1.0]
    low_df = summary_df[summary_df["scarcity_fraction"] == lowest_fraction]
    full_best = full_df.groupby("model", observed=True)[metric_mean].mean().idxmax()
    low_best = low_df.groupby("model", observed=True)[metric_mean].mean().idxmax()
    most_variable = (
        summary_df.groupby("model", observed=True)[f"{metric}_std"].mean().sort_values(ascending=False).index[0]
    )
    least_variable = (
        summary_df.groupby("model", observed=True)[f"{metric}_std"].mean().sort_values(ascending=True).index[0]
    )
    lines = [
        f"- The most stable model by the proposed stability index is `{best_overall_model}`.",
        f"- The best average full-data model is `{full_best}`, while the best average {lowest_fraction:.0%}-data model is `{low_best}`.",
        f"- `{least_variable}` has the lowest average seed-to-seed variability; `{most_variable}` has the highest.",
    ]
    if full_best != low_best:
        lines.append("- Model rankings change between full-data and low-data regimes, so robustness cannot be inferred from full-data performance alone.")
    else:
        lines.append("- The same model leads at full data and the lowest-data setting, but the stability index still captures degradation and variance.")
    return lines

