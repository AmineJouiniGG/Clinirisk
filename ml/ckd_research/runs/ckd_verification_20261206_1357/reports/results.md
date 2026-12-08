# CKD run results

- Training rows: 300; holdout rows: 100.
- Positive class: `ckd` (1); negative class: `notckd` (0).
- Selected by training-only mean 5-fold CV ROC-AUC: **Logistic Regression**.
- The holdout was not used for model selection or tuning.
- `pr_auc` is average precision.

## Stratified training cross-validation

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC | Average precision (PR-AUC) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.986667 ± 0.013944 | 0.994872 ± 0.011467 | 0.984211 ± 0.023538 | 0.990909 ± 0.020328 | 0.989331 ± 0.011266 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| Random Forest | 0.990000 ± 0.009129 | 0.989609 ± 0.014231 | 0.994737 ± 0.011769 | 0.982213 ± 0.024365 | 0.992069 ± 0.007241 | 0.999530 ± 0.001051 | 0.999712 ± 0.000645 |
| Stacking | 0.983333 ± 0.016667 | 0.989466 ± 0.014432 | 0.984068 ± 0.023619 | 0.982213 ± 0.024365 | 0.986592 ± 0.013516 | 0.999530 ± 0.001051 | 0.999712 ± 0.000645 |
| CatBoost | 0.980000 ± 0.021731 | 0.989316 ± 0.014649 | 0.978663 ± 0.029221 | 0.982213 ± 0.024365 | 0.983778 ± 0.017834 | 0.999530 ± 0.001051 | 0.999712 ± 0.000645 |
| XGBoost | 0.976667 ± 0.014907 | 0.984595 ± 0.022604 | 0.978663 ± 0.022106 | 0.973123 ± 0.040444 | 0.981321 ± 0.011849 | 0.999051 ± 0.001299 | 0.999449 ± 0.000756 |

## Holdout evaluation

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC | Average precision (PR-AUC) | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 0 | 62 |
| CatBoost | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 0 | 62 |
| XGBoost | 0.990000 | 1.000000 | 0.983871 | 1.000000 | 0.991870 | 1.000000 | 1.000000 | 38 | 0 | 1 | 61 |
| Stacking | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 0 | 62 |
| Logistic Regression | 0.960000 | 1.000000 | 0.935484 | 1.000000 | 0.966667 | 0.995756 | 0.997545 | 38 | 0 | 4 | 58 |

Scores describe this small, single-source dataset only; they do not
establish external validity, clinical utility, or diagnostic safety.
