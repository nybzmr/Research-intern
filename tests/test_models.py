from __future__ import annotations

import pandas as pd

from models.factory import MODEL_NAMES, build_model_pipeline


def test_model_registry_uses_final_classical_model_set() -> None:
    assert MODEL_NAMES == [
        "logistic_regression",
        "svm",
        "random_forest",
        "xgboost",
        "knn",
    ]


def test_knn_pipeline_handles_preprocessing_and_tiny_samples() -> None:
    X = pd.DataFrame(
        {
            "num": [0.0, 1.0, 2.0, 3.0],
            "cat": pd.Series(["a", "b", "a", "b"], dtype="category"),
        }
    )
    y = pd.Series([0, 0, 1, 1])
    model = build_model_pipeline(
        model_name="knn",
        X_reference=X,
        y_train=y,
        params={"n_neighbors": 99, "weights": "distance", "p": 2},
        random_state=11,
        class_weight=None,
        n_jobs=1,
    )

    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert model.named_steps["model"].effective_n_neighbors_ == len(y)
