from __future__ import annotations

import pandas as pd

from data.preprocessing import make_preprocessor


def test_preprocessor_fits_only_training_statistics_and_handles_unknown_categories() -> None:
    X_train = pd.DataFrame(
        {
            "num": [0.0, 2.0, None],
            "cat": pd.Series(["a", "a", None], dtype="category"),
        }
    )
    X_test = pd.DataFrame(
        {
            "num": [1000.0],
            "cat": pd.Series(["new_category"], dtype="category"),
        }
    )

    preprocessor = make_preprocessor(X_train)
    preprocessor.fit(X_train)
    transformed_test = preprocessor.transform(X_test)

    numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    assert numeric_imputer.statistics_[0] == 1.0
    assert transformed_test.shape[0] == 1

