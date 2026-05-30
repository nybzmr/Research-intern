"""Simple paired statistical comparisons."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_wilcoxon_table(metrics_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Run pairwise Wilcoxon signed-rank tests across matched runs."""
    if metrics_df.empty:
        return pd.DataFrame()

    pivot = metrics_df.pivot_table(
        index=["dataset", "scarcity_fraction", "seed"],
        columns="model",
        values=metric,
        aggfunc="mean",
    )
    rows: list[dict[str, object]] = []
    for model_a, model_b in combinations(sorted(pivot.columns), 2):
        paired = pivot[[model_a, model_b]].dropna()
        if paired.empty:
            continue
        diffs = paired[model_a] - paired[model_b]
        if np.allclose(diffs, 0):
            statistic = 0.0
            p_value = 1.0
        else:
            statistic, p_value = wilcoxon(paired[model_a], paired[model_b])
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "n_pairs": int(len(paired)),
                "mean_difference_a_minus_b": float(diffs.mean()),
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)

