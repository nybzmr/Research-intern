# Robustness of Tabular Machine Learning Models under Data Scarcity

This repository contains a reproducible experimental benchmark for studying how common tabular classification models degrade as labeled training data becomes scarce.

The benchmark compares exactly five model families:

- Logistic Regression
- SVM
- Random Forest
- XGBoost
- KNN

The main stress factor is training-set scarcity only. The validation and test sets are fixed for each dataset, while stratified subsets of the training split are sampled at multiple scarcity levels and repeated across random seeds.

## Project Layout

```text
configs/       Experiment configurations
data/          Dataset loading, splitting, scarcity sampling, preprocessing
models/        Model factories with a common sklearn-style interface
experiments/   End-to-end experiment runner
metrics/       Metrics, aggregation, statistical tests, stability index
plots/         Publication-style figure generation
utils/         Logging, configuration, filesystem helpers
tests/         Unit tests
results/       Raw predictions, metrics, tables, and copied configs
figures/       Generated figures
reports/       Markdown report-ready summary
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost may also require the OpenMP runtime:

```bash
brew install libomp
```

## Run the Full Benchmark

```bash
python -m experiments.run_experiments --config configs/experiment.yaml
```

The runner is resumable. Completed run-level metric files are reused unless `--force` is provided.

## Quick Smoke Run

```bash
python -m experiments.run_experiments --config configs/smoke.yaml
```

This runs a much smaller public tabular dataset configuration to verify the environment and output pipeline.

## Tests

```bash
pytest
```

## Outputs

The end-to-end runner writes:

- raw predictions to `results/predictions/`
- run-level metrics to `results/raw_metrics/`
- aggregated CSV and LaTeX-ready tables to `results/tables/`
- publication-style figures to `figures/`
- a concise report-ready summary to `reports/results_summary.md`

The main contribution is a transparent scarcity stability index that combines area under the scarcity learning curve, relative degradation from full to lowest data, and seed-to-seed variability.
