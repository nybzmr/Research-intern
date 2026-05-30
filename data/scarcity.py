"""Stratified scarcity sampling from the training split."""

from __future__ import annotations

import numpy as np
import pandas as pd


def scarcity_sample_indices(y: pd.Series, fraction: float, random_state: int) -> np.ndarray:
    """Return stratified training indices for a scarcity fraction.

    The function samples independently within each class so that small fractions
    preserve at least one example from every class whenever possible.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    if fraction == 1:
        return np.arange(len(y))

    rng = np.random.default_rng(random_state)
    selected: list[int] = []
    y_values = y.to_numpy()
    for label in sorted(pd.unique(y)):
        class_indices = np.flatnonzero(y_values == label)
        if len(class_indices) == 0:
            continue
        n_class = max(1, int(round(len(class_indices) * fraction)))
        n_class = min(n_class, len(class_indices))
        selected.extend(rng.choice(class_indices, size=n_class, replace=False).tolist())
    selected_array = np.array(selected, dtype=int)
    rng.shuffle(selected_array)
    return selected_array


def make_scarcity_subset(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    fraction: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Create a stratified scarcity subset from the training split."""
    indices = scarcity_sample_indices(y_train, fraction, random_state)
    return (
        X_train.iloc[indices].reset_index(drop=True),
        y_train.iloc[indices].reset_index(drop=True),
        indices,
    )

