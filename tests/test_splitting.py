from __future__ import annotations

import pandas as pd

from data.splitting import make_train_val_test_split


def test_train_val_test_split_sizes_and_stratification() -> None:
    X = pd.DataFrame({"x": range(100)})
    y = pd.Series([0] * 70 + [1] * 30)

    splits = make_train_val_test_split(
        X,
        y,
        test_size=0.2,
        validation_size=0.2,
        random_state=7,
    )

    assert len(splits.X_train) == 60
    assert len(splits.X_val) == 20
    assert len(splits.X_test) == 20
    assert splits.y_train.mean() == 0.3
    assert splits.y_val.mean() == 0.3
    assert splits.y_test.mean() == 0.3

