"""Run the full tabular data-scarcity robustness benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import ParameterGrid

from data.datasets import DatasetBundle, load_dataset
from data.scarcity import make_scarcity_subset
from data.splitting import DatasetSplits, make_train_val_test_split
from experiments.reporting import write_markdown_report
from metrics.aggregation import (
    add_mean_std_strings,
    aggregate_metric_summary,
    best_model_by_scarcity,
    collect_raw_metrics,
    compute_performance_drops,
    compute_rankings,
    compute_stability_index,
)
from metrics.classification import compute_metrics
from metrics.statistics import paired_wilcoxon_table
from models.factory import MODEL_NAMES, build_model_pipeline
from plots.figures import (
    plot_aggregate_drop,
    plot_full_vs_low,
    plot_learning_curves,
    plot_rank_stability,
    plot_seed_variability,
    plot_stability_index,
)
from utils.config import load_config
from utils.io import copy_config, ensure_dir, save_table, write_json
from utils.logging import configure_logging


LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to YAML config.")
    parser.add_argument("--force", action="store_true", help="Re-run completed model/scarcity/seed jobs.")
    args = parser.parse_args()

    configure_logging()
    warnings.filterwarnings("once", category=ConvergenceWarning)
    config = load_config(args.config)
    run_experiment_suite(config=config, config_path=args.config, force=args.force)


def run_experiment_suite(config: dict[str, Any], config_path: str | Path, force: bool = False) -> None:
    """Run all configured experiments and generate tables, plots, and report."""
    project_config = config["project"]
    output_dir = ensure_dir(project_config["output_dir"])
    figures_dir = ensure_dir(project_config["figures_dir"])
    reports_dir = ensure_dir(project_config["reports_dir"])
    raw_metrics_dir = ensure_dir(output_dir / "raw_metrics")
    predictions_dir = ensure_dir(output_dir / "predictions")
    tables_dir = ensure_dir(output_dir / "tables")
    ensure_dir(config["data"]["cache_dir"])
    copy_config(config_path, output_dir)

    model_names = list(config["models"].keys())
    _validate_model_names(model_names)

    for dataset_spec in config["data"]["datasets"]:
        dataset = load_dataset(
            spec=dataset_spec,
            cache_dir=config["data"]["cache_dir"],
            random_state=int(config["data"]["split"]["random_state"]),
        )
        LOGGER.info(
            "Loaded %s: %s rows, %s columns, class counts %s",
            dataset.dataset_id,
            len(dataset.X),
            dataset.X.shape[1],
            dataset.y.value_counts().sort_index().to_dict(),
        )
        splits = make_train_val_test_split(
            X=dataset.X,
            y=dataset.y,
            test_size=float(config["data"]["split"]["test_size"]),
            validation_size=float(config["data"]["split"]["validation_size"]),
            random_state=int(config["data"]["split"]["random_state"]),
        )
        _run_dataset_experiments(
            dataset=dataset,
            splits=splits,
            config=config,
            raw_metrics_dir=raw_metrics_dir,
            predictions_dir=predictions_dir,
            force=force,
        )

    _generate_outputs(
        config=config,
        raw_metrics_dir=raw_metrics_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        reports_dir=reports_dir,
    )


def _run_dataset_experiments(
    dataset: DatasetBundle,
    splits: DatasetSplits,
    config: dict[str, Any],
    raw_metrics_dir: Path,
    predictions_dir: Path,
    force: bool,
) -> None:
    experiment_config = config["experiment"]
    class_weight = experiment_config.get("class_weight")
    if class_weight in ("none", "null", None):
        class_weight = None
    n_jobs = experiment_config.get("n_jobs")
    max_tuning_configs = int(experiment_config.get("max_tuning_configs", 3))
    tune_metric = str(experiment_config.get("tune_metric", "balanced_accuracy"))

    for fraction in [float(value) for value in experiment_config["scarcity_fractions"]]:
        for seed in [int(value) for value in experiment_config["seeds"]]:
            X_subset, y_subset, subset_indices = make_scarcity_subset(
                splits.X_train,
                splits.y_train,
                fraction=fraction,
                random_state=seed,
            )
            for model_name in config["models"].keys():
                metric_path = _metric_path(raw_metrics_dir, dataset.dataset_id, model_name, fraction, seed)
                if metric_path.exists() and not force:
                    LOGGER.info(
                        "Skipping completed run: dataset=%s model=%s fraction=%.2f seed=%s",
                        dataset.dataset_id,
                        model_name,
                        fraction,
                        seed,
                    )
                    continue

                LOGGER.info(
                    "Running dataset=%s model=%s fraction=%.2f seed=%s train_n=%s",
                    dataset.dataset_id,
                    model_name,
                    fraction,
                    seed,
                    len(X_subset),
                )
                candidates = _select_parameter_configs(
                    param_grid=config["models"][model_name],
                    max_configs=max_tuning_configs,
                    random_state=seed + int(round(fraction * 1000)) + sum(ord(c) for c in model_name),
                )
                fitted_model, selected_params, validation_metrics = _fit_with_validation_tuning(
                    model_name=model_name,
                    candidates=candidates,
                    X_train=X_subset,
                    y_train=y_subset,
                    X_val=splits.X_val,
                    y_val=splits.y_val,
                    tune_metric=tune_metric,
                    seed=seed,
                    class_weight=class_weight,
                    n_jobs=n_jobs,
                )
                test_predictions = _predict_frame(
                    fitted_model,
                    splits.X_test,
                    splits.y_test,
                    dataset_id=dataset.dataset_id,
                    model_name=model_name,
                    fraction=fraction,
                    seed=seed,
                    split="test",
                )
                val_predictions = _predict_frame(
                    fitted_model,
                    splits.X_val,
                    splits.y_val,
                    dataset_id=dataset.dataset_id,
                    model_name=model_name,
                    fraction=fraction,
                    seed=seed,
                    split="validation",
                )
                test_metrics = compute_metrics(
                    test_predictions["y_true"],
                    test_predictions["y_pred"],
                    test_predictions["y_score"],
                )
                prediction_path = _prediction_path(
                    predictions_dir,
                    dataset.dataset_id,
                    model_name,
                    fraction,
                    seed,
                )
                ensure_dir(prediction_path.parent)
                pd.concat([val_predictions, test_predictions], ignore_index=True).to_csv(
                    prediction_path,
                    index=False,
                )
                row = {
                    "dataset": dataset.dataset_id,
                    "model": model_name,
                    "scarcity_fraction": fraction,
                    "seed": seed,
                    "train_size": int(len(X_subset)),
                    "full_train_size": int(len(splits.X_train)),
                    "class_counts_train_subset": json.dumps(
                        {
                            str(label): int(count)
                            for label, count in y_subset.value_counts().sort_index().items()
                        },
                        sort_keys=True,
                    ),
                    "selected_params": json.dumps(selected_params, sort_keys=True),
                    "target_classes": json.dumps(dataset.target_classes),
                    **test_metrics,
                    **{f"validation_{key}": value for key, value in validation_metrics.items()},
                }
                write_json(row, metric_path)


def _fit_with_validation_tuning(
    model_name: str,
    candidates: list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    tune_metric: str,
    seed: int,
    class_weight: str | None,
    n_jobs: int | None,
) -> tuple[Any, dict[str, Any], dict[str, float]]:
    best_score = -np.inf
    best_model = None
    best_params: dict[str, Any] = {}
    best_metrics: dict[str, float] = {}

    for params in candidates:
        model = build_model_pipeline(
            model_name=model_name,
            X_reference=X_train,
            y_train=y_train,
            params=params,
            random_state=seed,
            class_weight=class_weight,
            n_jobs=n_jobs,
        )
        model.fit(X_train, y_train)
        y_pred, y_score = _predict_arrays(model, X_val)
        validation_metrics = compute_metrics(y_val, y_pred, y_score)
        score = validation_metrics.get(tune_metric, np.nan)
        if np.isnan(score):
            score = -np.inf
        if score > best_score:
            best_score = float(score)
            best_model = model
            best_params = params
            best_metrics = validation_metrics

    if best_model is None:
        raise RuntimeError(f"No valid model was fitted for {model_name}.")
    return best_model, best_params, best_metrics


def _predict_arrays(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if probabilities.ndim == 2 and probabilities.shape[1] > 1:
            y_score = probabilities[:, 1]
        else:
            y_score = probabilities.ravel()
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X)
    else:
        y_score = y_pred
    return np.asarray(y_pred), np.asarray(y_score)


def _predict_frame(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_id: str,
    model_name: str,
    fraction: float,
    seed: int,
    split: str,
) -> pd.DataFrame:
    y_pred, y_score = _predict_arrays(model, X)
    return pd.DataFrame(
        {
            "dataset": dataset_id,
            "model": model_name,
            "scarcity_fraction": fraction,
            "seed": seed,
            "split": split,
            "row_id": np.arange(len(y)),
            "y_true": np.asarray(y),
            "y_pred": y_pred,
            "y_score": y_score,
        }
    )


def _select_parameter_configs(
    param_grid: dict[str, list[Any]],
    max_configs: int,
    random_state: int,
) -> list[dict[str, Any]]:
    all_configs = [dict(config) for config in ParameterGrid(param_grid)]
    if len(all_configs) <= max_configs:
        return all_configs
    rng = np.random.default_rng(random_state)
    selected_indices = rng.choice(len(all_configs), size=max_configs, replace=False)
    return [all_configs[int(index)] for index in selected_indices]


def _generate_outputs(
    config: dict[str, Any],
    raw_metrics_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    reports_dir: Path,
) -> None:
    primary_metric = str(config["experiment"]["primary_metric"])
    metrics_df = collect_raw_metrics(raw_metrics_dir)
    if metrics_df.empty:
        LOGGER.warning("No raw metrics found; skipping aggregation, plots, and report.")
        return

    metrics_df.to_csv(tables_dir / "raw_metrics_combined.csv", index=False)
    summary = aggregate_metric_summary(metrics_df)
    drops = compute_performance_drops(summary, primary_metric)
    rankings = compute_rankings(summary, primary_metric)
    best = best_model_by_scarcity(summary, primary_metric)
    stability_per_dataset, stability_overall = compute_stability_index(summary, primary_metric)
    pairwise = paired_wilcoxon_table(metrics_df, primary_metric)
    mean_std = add_mean_std_strings(summary, primary_metric)

    save_table(summary, tables_dir / "summary_metrics")
    save_table(mean_std, tables_dir / f"summary_{primary_metric}_mean_std")
    save_table(drops, tables_dir / f"performance_drops_{primary_metric}")
    save_table(rankings, tables_dir / f"rankings_{primary_metric}")
    save_table(best, tables_dir / f"best_model_by_scarcity_{primary_metric}")
    save_table(stability_per_dataset, tables_dir / f"stability_index_per_dataset_{primary_metric}")
    save_table(stability_overall, tables_dir / f"stability_index_overall_{primary_metric}")
    save_table(pairwise, tables_dir / f"pairwise_wilcoxon_{primary_metric}")

    plot_learning_curves(summary, primary_metric, figures_dir)
    plot_aggregate_drop(drops, primary_metric, figures_dir)
    plot_rank_stability(rankings, figures_dir)
    plot_seed_variability(metrics_df, primary_metric, figures_dir)
    plot_full_vs_low(summary, primary_metric, figures_dir)
    plot_stability_index(stability_overall, figures_dir)

    write_markdown_report(
        config=config,
        summary_df=summary,
        best_df=best,
        stability_overall_df=stability_overall,
        pairwise_df=pairwise,
        report_path=reports_dir / "results_summary.md",
        metric=primary_metric,
    )
    LOGGER.info("Wrote tables to %s, figures to %s, and report to %s", tables_dir, figures_dir, reports_dir)


def _validate_model_names(model_names: list[str]) -> None:
    missing = [model for model in model_names if model not in MODEL_NAMES]
    if missing:
        raise ValueError(f"Unsupported model names in config: {missing}")
    if set(model_names) != set(MODEL_NAMES):
        raise ValueError(f"Config must compare exactly these model families: {MODEL_NAMES}")


def _metric_path(
    raw_metrics_dir: Path,
    dataset_id: str,
    model_name: str,
    fraction: float,
    seed: int,
) -> Path:
    return raw_metrics_dir / dataset_id / model_name / f"{_fraction_label(fraction)}_seed{seed}.json"


def _prediction_path(
    predictions_dir: Path,
    dataset_id: str,
    model_name: str,
    fraction: float,
    seed: int,
) -> Path:
    return predictions_dir / dataset_id / model_name / f"{_fraction_label(fraction)}_seed{seed}.csv"


def _fraction_label(fraction: float) -> str:
    return f"frac_{int(round(fraction * 1000)):04d}"


if __name__ == "__main__":
    main()
