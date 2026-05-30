from __future__ import annotations

import pandas as pd

from data.scarcity import scarcity_sample_indices


def test_scarcity_sampling_is_reproducible_and_stratified() -> None:
    y = pd.Series([0] * 80 + [1] * 20)

    first = scarcity_sample_indices(y, fraction=0.25, random_state=13)
    second = scarcity_sample_indices(y, fraction=0.25, random_state=13)

    assert first.tolist() == second.tolist()
    sampled = y.iloc[first]
    assert len(sampled) == 25
    assert sampled.value_counts().sort_index().to_dict() == {0: 20, 1: 5}


def test_full_scarcity_fraction_returns_all_indices() -> None:
    y = pd.Series([0, 1, 0, 1])

    indices = scarcity_sample_indices(y, fraction=1.0, random_state=1)

    assert indices.tolist() == [0, 1, 2, 3]

