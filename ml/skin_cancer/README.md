# HAM10000 Skin Cancer Module

This module adds dermoscopic image classification to the existing Clinirisk repository.
It uses HAM10000 and does not replace the existing diabetes, heart, or kidney modules.

## Dataset

Download and extract HAM10000 under `data/raw/ham10000/`, or run:

```powershell
py -m pip install -r ml/skin_cancer/requirements.txt
py -m ml.skin_cancer.main download
```

Kaggle credentials are required if Kaggle prompts for access. KaggleHub accepts
`KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, or the legacy `~/.kaggle/kaggle.json`.

Then verify:

```powershell
py -m ml.skin_cancer.main validate
```

Train the CNN, extract embeddings, fit a lesion-grouped out-of-fold ensemble,
and write validation/test reports:

```powershell
py -m ml.skin_cancer.main train
```

The checked-in configuration is CPU-friendly: it freezes the ResNet-18 backbone
and trains the classifier head for five epochs. For GPU fine-tuning, set
`freeze_backbone` to `false`, increase `epochs`, and choose a suitable learning
rate. Checkpoints, group-aware splits, preprocessing configuration, and embedding models are saved under
`ml/skin_cancer/artifacts/`. Per-class reports, predictions, and confusion
matrices are written under `reports/skin_cancer/results/`.

## Isolated Class-Weight Experiments

The configuration option `class_weighting` accepts `inverse_frequency` (the
baseline) or `sqrt_inverse_frequency`. To compare them using the saved training
and validation splits without loading or evaluating the test split, run each
strategy into a new, empty experiment directory:

```powershell
py -m ml.skin_cancer.main train --class-weighting inverse_frequency --experiment-dir ml/skin_cancer/artifacts/experiments/phase2_class_weights/inverse_frequency --split-dir ml/skin_cancer/artifacts/splits --validation-only
py -m ml.skin_cancer.main train --class-weighting sqrt_inverse_frequency --experiment-dir ml/skin_cancer/artifacts/experiments/phase2_class_weights/sqrt_inverse_frequency --split-dir ml/skin_cancer/artifacts/splits --validation-only
```

Validation-only mode reads only `train.csv` and `validation.csv`; it does not
load the saved test split. Each run stores its checkpoint, reports, and weight
log beneath its own experiment directory. A non-empty experiment directory is
refused to prevent overwriting earlier outputs.

## Lesion-Balanced Sampler Experiment

The separate `lesion_balanced` sampler gives each lesion equal sampling mass
within its diagnosis, then balances total sampling mass across diagnoses. It
uses only training labels and lesion IDs. Keep inverse-frequency loss weights
for this comparison; do not combine this sampler with square-root weights.
Run it in a new directory:

```powershell
py -m ml.skin_cancer.main train --class-weighting inverse_frequency --sampling-strategy lesion_balanced --experiment-dir ml/skin_cancer/artifacts/experiments/phase2_weighted_sampler/inverse_frequency_lesion_balanced --split-dir ml/skin_cancer/artifacts/splits --validation-only
```

Validation-only mode continues to read only the saved training and validation
splits. The run records its sampler configuration and validation metrics in its
isolated output directory.

Generate Grad-CAM for an image after training:

```powershell
py -m ml.skin_cancer.main explain --image data/raw/ham10000/HAM10000_images_part_1/ISIC_0024306.jpg
```

Get research-only class scores from the selected model:

```powershell
py -m ml.skin_cancer.main predict --image data/raw/ham10000/HAM10000_images_part_1/ISIC_0024306.jpg
```

Scores are not clinically calibrated and are not a diagnosis. Grad-CAM visualizes
the ResNet-18 CNN, even if a different embedding model was selected for scoring.

Run tests:

```powershell
py -m pytest tests/test_skin_cancer.py -q
```

## Method

- Transfer learning with ResNet-18
- CPU-friendly frozen-backbone baseline
- ImageNet normalization
- Training-only augmentation
- Weighted class handling
- Patient/lesion-connected train, validation, and test groups
- Validation-based best checkpoint selection
- Independent test set for final reporting
- CNN embeddings and Random Forest/XGBoost models; CatBoost is used when
  installed and supported by the local Python toolchain
- Grouped out-of-fold stacking; model selection uses validation data
- Grad-CAM explanation support

## Limitations

HAM10000 is a public research dataset, not a clinical diagnostic system. Group identifiers
must be checked because lesion/patient metadata quality affects generalization estimates.
Results can vary across hardware and package versions.
