"""Filesystem and serialization helpers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    """Write JSON with stable indentation."""
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}.")
    return payload


def save_table(df: pd.DataFrame, path_stem: str | Path, index: bool = False) -> None:
    """Save a table as CSV and LaTeX."""
    stem = Path(path_stem)
    ensure_dir(stem.parent)
    df.to_csv(stem.with_suffix(".csv"), index=index)
    df.to_latex(stem.with_suffix(".tex"), index=index, escape=True)


def copy_config(config_path: str | Path, output_dir: str | Path) -> None:
    """Copy the active configuration into the results directory."""
    source = Path(config_path)
    destination = ensure_dir(output_dir) / "run_config.yaml"
    shutil.copy2(source, destination)

