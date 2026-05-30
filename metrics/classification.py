"""Classification metrics used consistently across all models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: Any, y_pred: Any, y_score: Any) -> dict[str, float]:
    """Compute primary, secondary, and imbalance-aware metrics."""
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    y_score_array = np.asarray(y_score)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true_array, y_pred_array)),
        "auroc": _safe_metric(roc_auc_score, y_true_array, y_score_array),
        "f1": float(f1_score(y_true_array, y_pred_array, zero_division=0)),
        "precision": float(precision_score(y_true_array, y_pred_array, zero_division=0)),
        "recall": float(recall_score(y_true_array, y_pred_array, zero_division=0)),
        "auprc": _safe_metric(average_precision_score, y_true_array, y_score_array),
    }


def _safe_metric(func: Any, y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(func(y_true, y_score))
    except ValueError:
        return float("nan")

