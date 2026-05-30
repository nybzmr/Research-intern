# Results Summary: Tabular Model Robustness under Data Scarcity

## Experimental Setup

Datasets:
- `adult`: UCI Adult income; mixed numeric/categorical features with missing values and class imbalance. capped at 6000 rows
- `credit_g`: UCI Statlog German Credit; small mixed numeric/categorical credit-risk dataset.
- `spambase`: UCI Spambase; medium-sized numeric binary classification dataset.
- `bank_marketing`: UCI Bank Marketing; medium-sized mixed tabular dataset with class imbalance. capped at 6000 rows

Models:
- `logistic_regression`
- `svm`
- `random_forest`
- `xgboost`
- `knn`

Scarcity levels: 100%, 75%, 50%, 25%, 10%, 5%
Primary metric: `balanced_accuracy`

## Best Model at Each Scarcity Level

| dataset        | scarcity_fraction   | model               |   balanced_accuracy_mean |
|:---------------|:--------------------|:--------------------|-------------------------:|
| adult          | 5%                  | logistic_regression |                 0.782191 |
| adult          | 10%                 | logistic_regression |                 0.800964 |
| adult          | 25%                 | xgboost             |                 0.809564 |
| adult          | 50%                 | xgboost             |                 0.81702  |
| adult          | 75%                 | xgboost             |                 0.813132 |
| adult          | 100%                | xgboost             |                 0.814225 |
| bank_marketing | 5%                  | logistic_regression |                 0.742857 |
| bank_marketing | 10%                 | logistic_regression |                 0.775121 |
| bank_marketing | 25%                 | logistic_regression |                 0.798989 |
| bank_marketing | 50%                 | xgboost             |                 0.817385 |
| bank_marketing | 75%                 | xgboost             |                 0.81934  |
| bank_marketing | 100%                | xgboost             |                 0.831092 |
| credit_g       | 5%                  | logistic_regression |                 0.582619 |
| credit_g       | 10%                 | logistic_regression |                 0.665238 |
| credit_g       | 25%                 | logistic_regression |                 0.705476 |
| credit_g       | 50%                 | logistic_regression |                 0.732857 |
| credit_g       | 75%                 | logistic_regression |                 0.747143 |
| credit_g       | 100%                | xgboost             |                 0.753333 |
| spambase       | 5%                  | random_forest       |                 0.903843 |
| spambase       | 10%                 | xgboost             |                 0.917618 |
| spambase       | 25%                 | xgboost             |                 0.939304 |
| spambase       | 50%                 | xgboost             |                 0.941879 |
| spambase       | 75%                 | xgboost             |                 0.949291 |
| spambase       | 100%                | random_forest       |                 0.950757 |

## Stability Index

The stability index combines normalized area under the scarcity learning curve (50%), resistance to low-data degradation (30%), and low seed variance (20%). Higher values indicate stronger robustness under data scarcity.

|   overall_rank | model               |   aulc |   relative_drop_lowest |   mean_seed_std |   stability_index |
|---------------:|:--------------------|-------:|-----------------------:|----------------:|------------------:|
|          1.000 | logistic_regression |  0.810 |                  0.088 |           0.012 |             0.876 |
|          2.000 | xgboost             |  0.816 |                  0.130 |           0.015 |             0.866 |
|          3.000 | svm                 |  0.803 |                  0.121 |           0.012 |             0.863 |
|          4.000 | random_forest       |  0.785 |                  0.142 |           0.015 |             0.847 |
|          5.000 | knn                 |  0.700 |                  0.078 |           0.019 |             0.823 |

## Pairwise Model Comparisons

| model_a             | model_b             |   n_pairs |   mean_difference_a_minus_b |   wilcoxon_statistic |   p_value |
|:--------------------|:--------------------|----------:|----------------------------:|---------------------:|----------:|
| knn                 | logistic_regression |       120 |                     -0.1078 |              11.0000 |    0.0000 |
| knn                 | xgboost             |       120 |                     -0.1103 |              26.0000 |    0.0000 |
| knn                 | random_forest       |       120 |                     -0.0794 |              27.5000 |    0.0000 |
| knn                 | svm                 |       120 |                     -0.0980 |              63.0000 |    0.0000 |
| random_forest       | xgboost             |       120 |                     -0.0309 |             849.0000 |    0.0000 |
| svm                 | xgboost             |       120 |                     -0.0122 |            1568.5000 |    0.0000 |
| logistic_regression | svm                 |       120 |                      0.0098 |            1729.0000 |    0.0000 |
| logistic_regression | random_forest       |       120 |                      0.0284 |            1823.5000 |    0.0000 |
| random_forest       | svm                 |       120 |                     -0.0187 |            2543.5000 |    0.0044 |
| logistic_regression | xgboost             |       120 |                     -0.0025 |            2840.0000 |    0.0386 |

## Key Takeaways

- The most stable model by the proposed stability index is `logistic_regression`.
- The best average full-data model is `xgboost`, while the best average 5%-data model is `logistic_regression`.
- `logistic_regression` has the lowest average seed-to-seed variability; `knn` has the highest.
- Model rankings change between full-data and low-data regimes, so robustness cannot be inferred from full-data performance alone.
