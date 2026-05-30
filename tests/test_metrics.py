from __future__ import annotations

import pytest

from metrics.classification import compute_metrics


def test_compute_metrics_known_values() -> None:
    metrics = compute_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        y_score=[0.1, 0.6, 0.7, 0.9],
    )

    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["auroc"] == pytest.approx(1.0)

