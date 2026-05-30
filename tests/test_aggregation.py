from __future__ import annotations

import pandas as pd

from metrics.aggregation import aggregate_metric_summary, compute_stability_index


def test_aggregation_and_stability_index() -> None:
    rows = []
    for seed in [1, 2]:
        rows.extend(
            [
                _row("a", "m1", 1.0, seed, 0.9),
                _row("a", "m1", 0.5, seed, 0.8),
                _row("a", "m2", 1.0, seed, 0.85),
                _row("a", "m2", 0.5, seed, 0.84),
            ]
        )
    summary = aggregate_metric_summary(pd.DataFrame(rows))
    per_dataset, overall = compute_stability_index(summary, "balanced_accuracy")

    assert not per_dataset.empty
    assert overall.iloc[0]["model"] == "m2"
    assert "stability_index" in overall.columns


def _row(dataset: str, model: str, fraction: float, seed: int, score: float) -> dict[str, object]:
    return {
        "dataset": dataset,
        "model": model,
        "scarcity_fraction": fraction,
        "seed": seed,
        "balanced_accuracy": score,
        "auroc": score,
        "f1": score,
        "precision": score,
        "recall": score,
        "auprc": score,
    }

