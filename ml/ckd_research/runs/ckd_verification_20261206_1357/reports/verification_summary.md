# CKD reproducibility and inference verification

Validation run: `runs/ckd_verification_20261206_1357/`

## Dataset and split checks

- The project raw source is `../../../../data/raw/ckd.csv`, SHA-256
  `0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694`.
- The dataset has 400 rows, 24 predictors, and the `class` target. It contains
  250 `ckd` and 150 `notckd` records, 1,012 missing cells, and no exact
  duplicate records.
- Training used 300 records and a stratified holdout of 100 records. The
  training metadata reports zero source-row overlap and zero identical
  predictor rows across the split.
- A separate near-neighbor check found no identical train/holdout predictor
  rows. Using a Gower-style mean distance (numeric differences divided by
  source-feature ranges; categorical values compared exactly; both missing
  values count as equal and one-sided missingness as a full mismatch), 37 of
  100 holdout rows had a nearest training-row distance at or below 0.05 and
  49 were at or below 0.10. These are exploratory thresholds, not a
  universally validated definition of a duplicate. The small, single-source
  dataset may contain similar observations, so holdout independence should
  not be overstated.

## Training and evaluation

All five classifiers were trained. Model selection used only the training
partition and 5-fold `StratifiedKFold` CV, selecting by mean ROC-AUC. Logistic
Regression was selected with mean ROC-AUC `1.000000` (standard deviation
`0.000000`). Fold-level results are in `cv_fold_metrics.csv`; aggregate results
and the final holdout comparison are in `results.md`.

| Model | Holdout accuracy | Sensitivity | Specificity | ROC-AUC | Average precision | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 0 | 62 |
| CatBoost | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 0 | 62 |
| XGBoost | 0.990000 | 0.983871 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 1 | 61 |
| Stacking | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 38 | 0 | 0 | 62 |
| Logistic Regression | 0.960000 | 0.935484 | 1.000000 | 0.995756 | 0.997545 | 38 | 0 | 4 | 58 |

These exceptionally high scores are reproducible for this fixed split, but the
100-row holdout comes from the same small source dataset. The similarity
analysis, dataset size, source limitations, and lack of external validation
mean they are not evidence of clinical reliability or generalization.

## Artifact and inference verification

`model_verification.json` records that the selected fitted pipeline and
`final_model.joblib` both reproduced all 100 saved holdout class predictions,
probabilities, and selected-model metrics. The maximum absolute probability
difference from the saved predictions was `1.11e-16`, within the `1e-12`
tolerance. The 24-feature input is validated and can be used without loading
the training data through the independent inference CLI documented in the
project README.

The sample inference CLI returned class `ckd` with probability
`0.9998109086801588`. This is a model output for a demonstration row, not a
diagnosis.

## SHAP verification

SHAP ran successfully on the selected fitted Logistic Regression pipeline. It
used a 30-row training-only background and explained 50 holdout rows. The
preprocessor was applied before explanation, encoded contributions were
aggregated to the 24 original predictor names, and the explained probability
was for the `ckd` positive class. Saved files include global importance,
per-row grouped SHAP values, beeswarm and bar plots, and a waterfall plot for
one holdout record. The largest mean absolute contributions in this run were
`hemo`, `rbcc`, `pcv`, `pot`, and `sg`. These describe model behavior on this
dataset, not causation or medical importance.

## Test and integration status

- Locked Linux/Python 3.12 environment dependency check: passed.
- CKD automated tests: `19 passed`; three non-failing Matplotlib/SHAP
  pending-deprecation warnings.
- The research model remains separate from the Clinirisk application. The
  research contract needs 24 predictors; the existing backend schema contains
  10 and the visible form collects fewer. No backend or frontend integration
  was performed.

Before application integration, define and approve a complete 24-feature input
contract or a validated data-import workflow, build a dedicated backend
adapter, pin the serving environment, add backend/frontend contract tests,
and validate the application-level model-loading and error behavior. Do not
fill absent clinical measurements with invented defaults or route research
predictions through the existing analytical fallback.
