# Clinirisk - HAM10000 Skin Lesion Classification Plan

## Objective

Build an academic, reproducible multiclass skin-lesion image classifier using HAM10000.
This system is experimental and must not present a prediction as a medical diagnosis.

## Dataset

HAM10000 is an image dataset published through Kaggle. The project will use image files
together with the supplied metadata CSV. The dataset has 10,015 dermoscopic images and seven
diagnostic categories. The exact metadata schema must be verified after download.

## Existing Project Integration

The existing Clinirisk repository already contains a FastAPI backend, tabular ML modules,
model artifacts, pytest tests, Docker configuration, and CI workflows.

The skin-lesion implementation is isolated in `ml/skin_cancer/`. Existing clinical models
and API behavior are not replaced.

## Implementation Phases

1. **Complete:** document dataset selection and environment requirements.
2. **Complete:** download/validate data and create connected patient/lesion-group splits.
3. **Complete:** resize and normalize images; apply augmentation only to training images.
4. **Complete:** train a pretrained ResNet-18 CPU baseline with a frozen backbone.
5. **Partial:** extract embeddings and train Random Forest and XGBoost. CatBoost support
   is implemented but was not run because this Windows/Python 3.15 environment lacks
   the Visual Studio C++ toolchain needed to build it.
6. **Complete:** fit the stacking classifier using five-fold group-aware out-of-fold
   predictions from training data.
7. **Complete:** compare validation metrics, select by macro F1, and report the selected
   model once on the held-out test split.
8. **Complete:** generate a Grad-CAM example and document research/clinical limitations.
9. **Complete:** serialize the checkpoint, preprocessing configuration, label mapping,
   grouped splits, metadata, embeddings, and ensemble models.
10. **Complete:** add a separate research-only `predict` CLI. No production API or
    Clinirisk clinical workflow was changed.
11. **Complete:** add focused tests and update module documentation.

## Run Results

- Dataset: 10,015 images, all matched to metadata; seven classes.
- Grouped split: 6,987 train / 1,530 validation / 1,498 test rows. All classes appear
  in each split, with no connected lesion-group overlap.
- Model selected on validation macro F1: stacking (0.454).
- Selected-model held-out test metrics: accuracy 0.636, macro precision 0.399,
  macro recall 0.523, macro F1 0.424, weighted F1 0.674.
- The low per-class performance, particularly for rare categories, means these results
  are not evidence of clinical reliability. Model scores are not calibrated.

## Patient-Level Validation

Use lesion or patient identifiers for grouped splitting when metadata provides them.
HAM10000 provides `lesion_id` but not `patient_id`; the split utility connects available
patient and lesion identifiers, and the verified split has no group overlap. A normal
row-level split is insufficient if several images belong to one lesion or patient.

## Hardware and Storage

- CPU: the checked-in configuration freezes the ResNet-18 backbone and trains its head
  for five epochs.
- GPU: recommended for full-backbone fine-tuning; set `freeze_backbone` to `false` and
  increase epochs in `config/skin_cancer.json`.
- RAM: at least 16 GB recommended.
- Storage: plan for at least 5-10 GB.
- Kaggle account/API credentials may be required if Kaggle prompts for dataset access.

## Reproducibility

- Fixed random seed
- Explicit train/validation/test splits
- Group-aware splitting
- Augmentation only in training
- Saved class mapping and configuration
- Test-set results reported only after model selection