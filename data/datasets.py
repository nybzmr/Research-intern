"""Dataset loaders for public tabular binary classification datasets."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import ssl
from typing import Any
from urllib.request import Request, urlopen
import zipfile

import certifi
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.preprocessing import LabelEncoder


@dataclass(frozen=True)
class DatasetBundle:
    """A loaded binary tabular dataset."""

    dataset_id: str
    description: str
    X: pd.DataFrame
    y: pd.Series
    target_classes: list[str]
    source: str


def load_dataset(spec: dict[str, Any], cache_dir: str | Path, random_state: int) -> DatasetBundle:
    """Load a configured public dataset and encode its binary target as 0/1."""
    source = str(spec["source"]).lower()
    if source == "openml":
        X, y = _load_openml(spec, cache_dir)
    elif source == "url_csv":
        X, y = _load_url_csv(spec, cache_dir)
    elif source == "sklearn":
        X, y = _load_sklearn(spec)
    else:
        raise ValueError(f"Unsupported dataset source: {source}")

    X = _clean_features(X)
    y = _clean_target(y)
    X, y = _drop_missing_target(X, y)
    y_encoded, target_classes = _encode_binary_target(y)

    max_rows = spec.get("max_rows")
    if max_rows is not None and len(X) > int(max_rows):
        X, y_encoded = _stratified_cap(X, y_encoded, int(max_rows), random_state)

    return DatasetBundle(
        dataset_id=str(spec["id"]),
        description=str(spec.get("description", "")),
        X=X.reset_index(drop=True),
        y=y_encoded.reset_index(drop=True),
        target_classes=target_classes,
        source=source,
    )


def _load_openml(spec: dict[str, Any], cache_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    dataset = fetch_openml(
        name=str(spec["openml_name"]),
        version=spec.get("version"),
        as_frame=True,
        data_home=str(cache_dir),
        parser="auto",
    )
    if dataset.data is None or dataset.target is None:
        raise ValueError(f"OpenML dataset {spec['openml_name']} does not expose data and target.")
    return dataset.data.copy(), pd.Series(dataset.target, name="target")


def _load_sklearn(spec: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    name = str(spec["sklearn_name"]).lower()
    if name != "breast_cancer":
        raise ValueError(f"Unsupported sklearn dataset: {name}")
    bunch = load_breast_cancer(as_frame=True)
    return bunch.data.copy(), pd.Series(bunch.target, name="target")


def _load_url_csv(spec: dict[str, Any], cache_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    local_path = _cached_download(
        url=str(spec["url"]),
        cache_dir=Path(cache_dir) / "url_csv",
        file_name=str(spec.get("file_name") or Path(str(spec["url"])).name),
    )
    read_kwargs = {
        "sep": spec.get("sep", ","),
        "header": spec.get("header", "infer"),
        "skipinitialspace": bool(spec.get("skipinitialspace", False)),
    }
    if spec.get("columns") is not None:
        read_kwargs["names"] = spec["columns"]
    if spec.get("na_values") is not None:
        read_kwargs["na_values"] = spec["na_values"]

    archive_member = spec.get("archive_member")
    if archive_member:
        with zipfile.ZipFile(local_path) as archive:
            with archive.open(str(archive_member)) as handle:
                frame = pd.read_csv(handle, **read_kwargs)
    else:
        frame = pd.read_csv(local_path, **read_kwargs)

    target_column = spec.get("target_column", -1)
    if isinstance(target_column, int):
        target_name = frame.columns[target_column]
    else:
        target_name = target_column
    y = frame[target_name]
    X = frame.drop(columns=[target_name])
    return X, pd.Series(y, name="target")


def _cached_download(url: str, cache_dir: Path, file_name: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / file_name
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    context = ssl.create_default_context(cafile=certifi.where())
    request = Request(url, headers={"User-Agent": "tabular-scarcity-robustness/1.0"})
    with urlopen(request, context=context, timeout=120) as response:
        local_path.write_bytes(response.read())
    return local_path


def _clean_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X = X.replace({"?": np.nan, "": np.nan})
    for column in X.columns:
        if pd.api.types.is_object_dtype(X[column]):
            X[column] = X[column].astype("category")
    return X


def _clean_target(y: pd.Series) -> pd.Series:
    return pd.Series(y).replace({"?": np.nan, "": np.nan})


def _drop_missing_target(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    mask = y.notna()
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)


def _encode_binary_target(y: pd.Series) -> tuple[pd.Series, list[str]]:
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y.astype(str))
    classes = [str(value) for value in encoder.classes_]
    if len(classes) != 2:
        raise ValueError(f"Expected a binary target, found {len(classes)} classes: {classes}")
    return pd.Series(encoded, name="target"), classes


def _stratified_cap(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    if max_rows <= 0:
        raise ValueError("max_rows must be positive when provided.")
    rng = np.random.default_rng(random_state)
    selected: list[int] = []
    for label in sorted(y.unique()):
        class_indices = np.flatnonzero(y.to_numpy() == label)
        class_share = len(class_indices) / len(y)
        n_class = max(1, int(round(class_share * max_rows)))
        n_class = min(n_class, len(class_indices))
        selected.extend(rng.choice(class_indices, size=n_class, replace=False).tolist())
    if len(selected) > max_rows:
        selected = rng.choice(np.array(selected), size=max_rows, replace=False).tolist()
    rng.shuffle(selected)
    return X.iloc[selected].reset_index(drop=True), y.iloc[selected].reset_index(drop=True)
