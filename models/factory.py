"""Common model factory for all benchmarked model families."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from data.preprocessing import make_preprocessor


MODEL_NAMES = [
    "logistic_regression",
    "svm",
    "random_forest",
    "xgboost",
    "knn",
]


class ConfigurableKNNClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible KNN wrapper with safe handling for tiny samples."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        p: int = 2,
        metric: str = "minkowski",
        n_jobs: int | None = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.metric = metric
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> "ConfigurableKNNClassifier":
        y_array = np.asarray(y)
        if len(y_array) == 0:
            raise ValueError("KNN requires at least one training sample.")
        self.effective_n_neighbors_ = min(int(self.n_neighbors), len(y_array))
        self.model_ = KNeighborsClassifier(
            n_neighbors=self.effective_n_neighbors_,
            weights=self.weights,
            p=int(self.p),
            metric=self.metric,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X, y_array)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.model_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)


def build_model_pipeline(
    model_name: str,
    X_reference: Any,
    y_train: Any,
    params: dict[str, Any],
    random_state: int,
    class_weight: str | None,
    n_jobs: int | None,
) -> Pipeline:
    """Build an unfitted preprocessing + classifier pipeline."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name}. Expected one of {MODEL_NAMES}.")

    preprocessor = make_preprocessor(X_reference)
    classifier = _build_classifier(
        model_name=model_name,
        y_train=y_train,
        params=params,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=n_jobs,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", classifier),
        ]
    )


def _build_classifier(
    model_name: str,
    y_train: Any,
    params: dict[str, Any],
    random_state: int,
    class_weight: str | None,
    n_jobs: int | None,
) -> Any:
    normalized_params = _normalize_params(params)

    if model_name == "logistic_regression":
        return LogisticRegression(
            C=float(normalized_params.get("C", 1.0)),
            class_weight=class_weight,
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state,
        )

    if model_name == "svm":
        return SVC(
            C=float(normalized_params.get("C", 1.0)),
            kernel=str(normalized_params.get("kernel", "rbf")),
            gamma=normalized_params.get("gamma", "scale"),
            class_weight=class_weight,
            probability=True,
            random_state=random_state,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(normalized_params.get("n_estimators", 150)),
            max_depth=normalized_params.get("max_depth"),
            min_samples_leaf=int(normalized_params.get("min_samples_leaf", 1)),
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for the configured XGBoost model. "
                "Install dependencies with `pip install -r requirements.txt`."
            ) from exc

        return XGBClassifier(
            n_estimators=int(normalized_params.get("n_estimators", 100)),
            max_depth=int(normalized_params.get("max_depth", 3)),
            learning_rate=float(normalized_params.get("learning_rate", 0.1)),
            subsample=float(normalized_params.get("subsample", 1.0)),
            colsample_bytree=float(normalized_params.get("colsample_bytree", 1.0)),
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
            scale_pos_weight=_scale_pos_weight(y_train),
        )

    if model_name == "knn":
        return ConfigurableKNNClassifier(
            n_neighbors=int(normalized_params.get("n_neighbors", 5)),
            weights=str(normalized_params.get("weights", "uniform")),
            p=int(normalized_params.get("p", 2)),
            metric=str(normalized_params.get("metric", "minkowski")),
            n_jobs=n_jobs,
        )

    raise AssertionError("Unhandled model name.")


def _normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    return dict(params)


def _scale_pos_weight(y_train: Any) -> float:
    y_array = np.asarray(y_train)
    positives = float(np.sum(y_array == 1))
    negatives = float(np.sum(y_array == 0))
    if positives == 0:
        return 1.0
    return max(negatives / positives, 1e-6)
