# Clinirisk — CKD research module

Reproducible, research-only workflow for the Chronic Kidney Disease (CKD)
dataset referenced as D12 in the project article. This repository does not
provide a clinical diagnostic tool.

## Dataset choice and provenance

The selected source is the 400-row CKD dataset listed as D12 in the article:
[Kaggle: Chronic Kidney Disease dataset](https://www.kaggle.com/datasets/mansoordaku/ckdisease).
Kaggle's page says the data originated from UCI. Kaggle's current download
endpoint returned HTTP 404 during project setup, so the checked-in raw CSV is
the corresponding original dataset fetched from the official
[UCI CKD dataset page](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
and [UCI CSV endpoint](https://archive.ics.uci.edu/static/public/336/data.csv).
UCI lists the dataset under CC BY 4.0; attribution is recorded in
`reports/dataset_selection.md`.

The downloaded file was verified before use:

- 400 observations and 25 columns: 24 predictors plus the `class` target.
- 250 `ckd` and 150 `notckd` rows (62.5% CKD).
- 1,012 missing cells; missing entries are retained in the raw copy.
- No exact duplicate rows in the source file.
- No identifier column is present.

The reference article calls D12 “25 attributes”; the presentation calls it
“24 variables.” These are consistent if the former counts the target column
and the latter counts only predictors. The presentation's stated class counts
(250 sick, 150 healthy) imply 62.5% sick, not the 37.5% shown on its slide.
The article's `150/250` ordering is not labelled there; the source confirms
the positive/negative counts above.

See [the dataset comparison and limitations](reports/dataset_selection.md)
and [model evaluation report](reports/results.md) before interpreting results.

## Setup

The backend inference package supports Python 3.11 and 3.12; both compatible
runtime dependency sets are recorded in the CKD artifact manifest.
On Linux x86-64, requirements install XGBoost's official CPU-only wheel to
avoid downloading unused GPU runtime libraries.

```bash
cd ml/ckd_research
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` records the tested Linux x86-64 / Python 3.12
environment. `requirements.txt` remains the supported version range for other
platforms; those installations are not byte-for-byte locked.

Install Jupyter separately if you want to open and run the notebooks.

## Run a reproducible workflow

Use a new run directory so the existing audited outputs remain untouched:

```bash
RUN_DIR="runs/validation_YYYYMMDD_HHMM"
PYTHONPATH=src python -m ckd.eda --output-dir "$RUN_DIR"
PYTHONPATH=src python -m ckd.train --output-dir "$RUN_DIR"
PYTHONPATH=src python -m ckd.explainability \
  --bundle-path "$RUN_DIR/models/model_bundle.joblib" \
  --features-path "$RUN_DIR/data/processed/test_features.csv" \
  --background-path "$RUN_DIR/data/processed/background_features.csv" \
  --output-dir "$RUN_DIR/reports/shap"
PYTHONPATH=src python -m ckd.verify_artifact \
  --bundle-path "$RUN_DIR/models/model_bundle.joblib" \
  --features-path "$RUN_DIR/data/processed/test_features.csv" \
  --predictions-path "$RUN_DIR/data/processed/test_predictions.csv" \
  --metrics-path "$RUN_DIR/reports/test_metrics.csv" \
  --output-json "$RUN_DIR/reports/model_verification.json"
```

Replace the placeholder run name with a unique directory. EDA, training, SHAP,
and verification each refuse to replace existing outputs unless their
`--overwrite` option is passed. Back up a run before opting into replacement.
On Windows PowerShell, set `$env:PYTHONPATH = "src"` before each command.

EDA writes quality summaries and figures plus a normalized CSV; it does not
impute values. Training removes only exact full-row duplicates, then uses a
stratified 75/25 split (seed 42). The five models are compared using
training-only stratified 5-fold CV. All imputers, one-hot encoding, and numeric
scaling live inside the estimator pipeline, so each CV fold fits its own
preprocessor. The holdout is reserved for final evaluation and does not select
models or tune parameters.

Metrics treat `ckd` as positive (`1`) and `notckd` as negative (`0`).
Sensitivity/recall is TP/(TP+FN); specificity is TN/(TN+FP); precision is
TP/(TP+FP); F1 is the harmonic mean of precision and recall. ROC-AUC uses
predicted CKD probabilities. `pr_auc` is average precision, not trapezoidal
area under the precision-recall curve. The selection rule is highest
training-CV mean ROC-AUC, with mean sensitivity as a tie-breaker.

The workflow writes `cv_metrics.csv` and `cv_fold_metrics.csv`, including fold
number, seed, and split count; holdout metrics, predictions, and plots; and
`environment.json` with the Python/platform, installed package versions, UTC
execution time, Git branch/commit/dirty state, raw data SHA-256, seed, and
training configuration.

## Independent inference

The model bundle contains the selected fitted pipeline and can be loaded
without the training dataset. The independent inference entry point requires
exactly the 24 predictors, validates values and categorical domains, and
reorders fields to the pipeline's documented schema. It rejects missing
values, unknown categories, incorrect types, missing columns, and extra
fields, and returns a predicted class and CKD probability. It does not retrain
or invent input values:

```bash
PYTHONPATH=src python -m ckd.inference \
  --bundle-path "$RUN_DIR/models/model_bundle.joblib" \
  --input-json examples/inference_sample.json
```

The sample is one complete row from the cited public UCI dataset and is
provided only to demonstrate the interface. Outputs are research predictions,
not diagnoses.

The verification command reloads the serialized model, reproduces the saved
holdout classes and probabilities, recomputes all holdout metrics, and checks
them against the CSV within an absolute tolerance of `1e-12`. A successful
verification summary is written to `model_verification.json`.

## SHAP methodology

The explainability step uses model-agnostic permutation SHAP on the selected
fitted pipeline. It passes the numeric transformed matrix (including encoded
categoricals) and uses a saved training-only background. Global SHAP
contributions are grouped back to the original 24 predictors; outputs include
global importance, summary plots, per-row contributions, and a local
waterfall. SHAP describes this model's behavior and feature associations, not
causality or medical importance.

## Outputs

- `data/raw/ckd.csv`: untouched source CSV.
- `data/processed/ckd_cleaned.csv`: normalized values and corrected types,
  with missing values still missing.
- `data/processed/test_features.csv`: holdout features used for explanations.
  The `source_row` column aligns each saved row with holdout predictions.
- `data/processed/split_manifest.csv`: source row, split assignment, and target
  for auditing train/holdout separation.
- `data/processed/background_features.csv`: training-only SHAP background.
- `reports/eda/`: missingness, distributions, and data-quality plots/tables.
- `reports/cv_metrics.csv`, `reports/cv_fold_metrics.csv`,
  `reports/test_metrics.csv`: model metrics.
- `reports/environment.json`: environment, source hash, Git state, and training
  configuration.
- `$RUN_DIR/reports/results.md`: run-specific CV/holdout tables and limitations
  when training with an output directory.
- `reports/model_verification.json`: saved-model prediction/metric comparison.
- `reports/results.md`: evaluation protocol, score comparison, and limitations.
- `$RUN_DIR/reports/verification_summary.md`: reproducibility, artifact,
  SHAP, and split-similarity checks for the completed validation run.
- `reports/figures/`: confusion matrices, ROC and precision-recall curves.
- `reports/shap/`: global importance, summary/bar plots, and a case-level
  waterfall plot.
- `models/`: locally generated fitted pipelines and selected final model. The
  repository-wide `.gitignore` excludes `*.joblib`; a clean checkout must run
  training before explanations or inference can load these files.
- `examples/inference_sample.json`: complete 24-predictor demonstration input.

When using `--output-dir "$RUN_DIR"`, the same structure is nested under that
run directory (for example, `$RUN_DIR/reports` and `$RUN_DIR/models`).

Run tests with:

```bash
PYTHONPATH=src python -m pytest
```

## Application integration and artifact provisioning

The application has a separate **CKD Research** page that collects the 24
required predictors and submits them to `POST /api/ckd/predictions`. The
prediction endpoint requires authentication. `GET /api/ckd/readiness` reports
`ready`, `unavailable`, or `incompatible` without requiring authentication.
The research endpoint does not persist results and never calls the legacy
analytical fallback.

The existing kidney patient form remains on the legacy `/api/patients`
workflow; it has not been redirected to the research model. Diabetes, heart,
and legacy kidney workflows remain separate from this research interface.
See [`reports/integration_assessment.md`](reports/integration_assessment.md)
for the integration boundaries and recorded verification.

The deployable model binary is intentionally Git-ignored. Provision the
approved artifact at
`ml/artifacts/ckd_research/ckd_logistic_regression_v1.joblib`; the versioned
`ml/artifacts/ckd_research/manifest-v1.json` records its feature schema,
runtime compatibility, and expected SHA-256. Verify the provisioned file from
the repository root with:

```bash
sha256sum ml/artifacts/ckd_research/ckd_logistic_regression_v1.joblib
```

The digest must match the `artifact_sha256` value in the manifest. Docker
Compose mounts `ml/artifacts` read-only. Missing or incompatible artifacts
leave readiness unavailable/incompatible and prediction requests return 503;
the application does not fall back to the legacy model. A clean checkout must
receive the artifact through an approved artifact-distribution process before
CKD Research inference can become ready.

### Training-source provenance

The manifest's `training.source_commit` records the repository HEAD at
training time. The recorded verification environment reports that same commit
and `working_tree_dirty: true`. A dirty flag does not identify which uncommitted
files were used or preserve their contents; the commit therefore does not prove
the exact source snapshot used to create the model. No source-diff hash or
clean training commit is recorded. The model checksum and evaluation results
remain as recorded; this provenance limitation does not change them.

### Request handling and production deployment

The CKD endpoint processes submitted features for inference and returns the
result; the CKD route does not write those features or predictions to the
patient database. CKD code does not explicitly log submitted values. It does
log an unexpected inference exception with a traceback; exception details
from dependencies may appear in application logs, so production log access
should be restricted and traceback handling reviewed.

The Compose configuration exposes HTTP ports and does not configure TLS.
Production deployments must terminate HTTPS at a trusted ingress or reverse
proxy and restrict direct access to the backend port. Reverse proxies, APM
agents, and infrastructure logging may retain request data if configured to
capture bodies or related diagnostics; review those systems' settings. This
documentation does not establish that external logging is disabled or define
a data-retention policy.

## Research and clinical limitations

This is a small, single-source dataset with substantial missingness and
potentially outdated sampling. A random holdout from this dataset is not
external validation. Metrics and SHAP values describe this fitted model and
dataset only; they do not establish clinical utility, causality, or safety.
Predictions must not be used to diagnose or treat a person.
