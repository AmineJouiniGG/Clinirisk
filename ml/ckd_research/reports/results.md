# CKD model results

## Evaluation protocol

The verified 400-row source was stratified into 300 training rows and a
100-row holdout (seed 42). Five-fold stratified cross-validation on the
training partition alone selected the saved model by mean ROC-AUC. The
holdout was not used for model selection or tuning. At the default 0.5
classification threshold, the holdout contains 62 CKD-positive and 38
non-CKD cases.

Preprocessing is fitted inside each model pipeline and each CV fold. Models
compared: logistic regression, random forest, XGBoost, CatBoost, and stacking
(RF + XGBoost + CatBoost, with logistic regression as the meta-model).
PR-AUC in the CSV is average precision.

## Training-only cross-validation

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9867 | 0.9949 | 0.9842 | 0.9909 | 0.9893 | 1.0000 | 1.0000 |
| Random Forest | 0.9900 | 0.9896 | 0.9947 | 0.9822 | 0.9921 | 0.9995 | 0.9997 |
| Stacking | 0.9833 | 0.9895 | 0.9841 | 0.9822 | 0.9866 | 0.9995 | 0.9997 |
| CatBoost | 0.9800 | 0.9893 | 0.9787 | 0.9822 | 0.9838 | 0.9995 | 0.9997 |
| XGBoost | 0.9767 | 0.9846 | 0.9787 | 0.9731 | 0.9813 | 0.9991 | 0.9994 |

Displayed scores are rounded; full means and fold standard deviations are in
`cv_metrics.csv`. Logistic regression was selected because its training-only
mean ROC-AUC was highest (1.000 versus 0.99953 for the next group). The
near-ties and small differences should not be treated as meaningful without
external data.

## Final holdout comparison

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC | PR-AUC | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| CatBoost | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| Stacking | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| XGBoost | 0.990 | 1.000 | 0.984 | 1.000 | 0.992 | 1.000 | 1.000 | 1 |
| Logistic Regression (selected by CV) | 0.960 | 1.000 | 0.935 | 1.000 | 0.967 | 0.996 | 0.998 | 4 |

Each model had 38 true negatives and zero false positives on this particular
holdout. The Random Forest, CatBoost, and Stacking models tied on holdout
metrics, but those test results were not used to change the preselected final
model. Logistic regression is therefore the serialized final model, while
the other fitted pipelines are retained for comparison. See
`test_metrics.csv` and `figures/` for full values and confusion matrices.

## SHAP summary

The selected logistic-regression pipeline was explained using permutation
SHAP on its transformed numeric matrix (including one-hot encoded
categoricals). Mean absolute attribution, aggregated back to original input
fields, ranked hemoglobin (`hemo`), packed cell volume (`pcv`), red blood cell
count (`rbcc`), specific gravity (`sg`), and diabetes mellitus (`dm`) highest
for the explained holdout sample. Encoded-feature beeswarm and bar plots and a
single-case waterfall plot are saved under `shap/`.

These are associations used by the fitted model, not causal or clinical
explanations. The attribution sample is limited to 50 holdout rows.

## Interpretation limits

Near-perfect validation and holdout scores are empirical results on one small
public dataset, not evidence of clinical reliability. The data contain 400
records, substantial missingness, and a single-source sampling frame. No
external or temporal validation was performed, and the split does not prove
independence by patient or institution. The values and SHAP explanations
must not be used for diagnosis or treatment.
