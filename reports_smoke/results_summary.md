# Results Summary: Tabular Model Robustness under Data Scarcity

## Experimental Setup

Datasets:
- `breast_cancer`: Wisconsin breast cancer; public numeric binary classification dataset.

Models:
- `logistic_regression`
- `svm`
- `random_forest`
- `xgboost`
- `knn`

Scarcity levels: 100%, 25%
Primary metric: `balanced_accuracy`

## Best Model at Each Scarcity Level

| dataset       | scarcity_fraction   | model               |   balanced_accuracy_mean |
|:--------------|:--------------------|:--------------------|-------------------------:|
| breast_cancer | 25%                 | random_forest       |                 0.957341 |
| breast_cancer | 100%                | logistic_regression |                 0.981151 |

## Stability Index

The stability index combines normalized area under the scarcity learning curve (50%), resistance to low-data degradation (30%), and low seed variance (20%). Higher values indicate stronger robustness under data scarcity.

|   overall_rank | model               |   aulc |   relative_drop_lowest |   mean_seed_std |   stability_index |
|---------------:|:--------------------|-------:|-----------------------:|----------------:|------------------:|
|          1.000 | random_forest       |  0.959 |                  0.003 |           0.000 |             0.978 |
|          2.000 | logistic_regression |  0.967 |                  0.028 |           0.000 |             0.975 |
|          3.000 | xgboost             |  0.944 |                  0.000 |           0.000 |             0.972 |
|          4.000 | knn                 |  0.950 |                  0.025 |           0.000 |             0.968 |
|          5.000 | svm                 |  0.945 |                  0.046 |           0.000 |             0.959 |

## Pairwise Model Comparisons

| model_a             | model_b             |   n_pairs |   mean_difference_a_minus_b |   wilcoxon_statistic |   p_value |
|:--------------------|:--------------------|----------:|----------------------------:|---------------------:|----------:|
| knn                 | logistic_regression |         2 |                     -0.0169 |               0.0000 |    0.5000 |
| logistic_regression | svm                 |         2 |                      0.0223 |               0.0000 |    0.5000 |
| logistic_regression | xgboost             |         2 |                      0.0233 |               0.0000 |    0.5000 |
| random_forest       | xgboost             |         2 |                      0.0149 |               0.0000 |    0.5000 |
| knn                 | random_forest       |         2 |                     -0.0084 |               1.0000 |    1.0000 |
| knn                 | svm                 |         2 |                      0.0055 |               1.0000 |    1.0000 |
| knn                 | xgboost             |         2 |                      0.0064 |               1.0000 |    1.0000 |
| logistic_regression | random_forest       |         2 |                      0.0084 |               1.0000 |    1.0000 |
| random_forest       | svm                 |         2 |                      0.0139 |               1.0000 |    1.0000 |
| svm                 | xgboost             |         2 |                      0.0010 |               1.0000 |    1.0000 |

## Key Takeaways

- The most stable model by the proposed stability index is `random_forest`.
- The best average full-data model is `logistic_regression`, while the best average 25%-data model is `random_forest`.
- `knn` has the lowest average seed-to-seed variability; `knn` has the highest.
- Model rankings change between full-data and low-data regimes, so robustness cannot be inferred from full-data performance alone.
