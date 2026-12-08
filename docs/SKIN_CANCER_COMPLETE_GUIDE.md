# HAM10000 Skin Cancer Module — Complete Technical Guide & Experimental Results

> **Research Prototype Disclaimer:** This module is a machine learning research prototype built on the public **HAM10000** dataset. Its output scores are **not clinically calibrated** and **must not be used as a medical diagnosis**.

---

## 1. System Overview (End-to-End Architecture)

The Skin Cancer module adds dermoscopic image classification (7 lesion classes) to **Clinirisk** without modifying the existing tabular disease modules (diabetes, heart, kidney).

```text
Raw HAM10000 (10,015 images + metadata CSV)
   │
   ▼
[1] Data Validation & Group-Aware Split (load_data.py)
   │  └─ Union-Find on lesion_id/patient_id → 70% Train / 15% Val / 15% Test (0 leakage)
   ▼
[2] Image Preprocessing & Augmentation (preprocess.py)
   │  └─ RGB → Resize 224×224 → Train-only flips/rotation/jitter → ImageNet Normalization
   ▼
[3] ResNet-18 CNN Training (train.py)
   │  └─ Frozen backbone (5 epochs, AdamW, weighted CrossEntropyLoss) → Best Val Loss checkpoint
   ▼
[4] Embedding Extraction & Out-of-Fold Stacking (train.py + ensemble.py)
   │  ├─ Extract 512-dim ResNet-18 features (train & val)
   │  ├─ Train Random Forest & XGBoost on embeddings (CatBoost if installed)
   │  ├─ 5-fold StratifiedGroupKFold OOF → Logistic Regression meta-classifier (Stacking)
   │  └─ Select best model on Validation Macro F1 → model_selection.json
   ▼
[5] Evaluation & Explainability (evaluate.py + explain.py)
   │  ├─ Per-class Precision / Recall / F1 + Confusion Matrix (CSV & JSON)
   │  └─ Grad-CAM heatmaps from ResNet-18 layer4[-1]
   ▼
[6] Production Serving (predict.py → FastAPI backend → Web UI)
      └─ POST /api/skin-cancer/predict (JWT auth, ≤10 MiB, JPEG/PNG/WebP)
```

---

## 2. Dataset & The 7 Target Classes

The **HAM10000** dataset contains **10,015 dermoscopic images** across **7,470 unique lesion groups** (`lesion_id`). Because a single skin lesion can have multiple photographs, splitting randomly by image would leak the same lesion across train and test sets.

### Target Classes (`HAM10000_CLASS_ORDER`)

| Code | Meaning | French UI Label |
| :--- | :--- | :--- |
| `akiec` | Actinic keratoses / intraepithelial carcinoma | Actinique / intraépithélielle |
| `bcc` | Basal cell carcinoma | Basocellulaire |
| `bkl` | Benign keratosis-like lesions | Type kératose bénigne |
| `df` | Dermatofibroma | Dermatofibrome |
| `mel` | Melanoma | Mélanome |
| `nv` | Melanocytic nevi | Nævus mélanocytaire |
| `vasc` | Vascular lesions | Vasculaire |

### Leakage-Free Grouped Split (`seed = 42`, `group_column = lesion_id`)

From `ml/skin_cancer/artifacts/split_summary.json`:

| Split | Images (Rows) | Unique Lesion Groups | `nv` | `bkl` | `mel` | `bcc` | `akiec` | `vasc` | `df` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | **6,987** | 5,228 | 4,679 | 773 | 759 | 348 | 230 | 105 | 93 |
| **Validation (15%)** | **1,530** | 1,121 | 1,032 | 175 | 174 | 69 | 51 | 21 | 8 |
| **Test (15%)** | **1,498** | 1,121 | 994 | 151 | 180 | 97 | 46 | 16 | 14 |
| **Total** | **10,015** | **7,470** | **6,705** | **1,099** | **1,113** | **514** | **327** | **142** | **115** |

Notice the **severe class imbalance**: `nv` makes up **67.0%** of the training set (4,679 images), while `df` (93 images, 1.3%) and `vasc` (105 images, 1.5%) are rare.

---

## 3. How Each Pipeline Step Works

### Step 1: Data Loading & Anti-Leakage Grouping (`ml/skin_cancer/load_data.py`)
* `load_ham10000()` locates the metadata CSV, checks for duplicate `image_id`s, maps every row to its `.jpg`/`.jpeg`/`.png` file, and validates that all `dx` labels are in the 7 expected classes.
* `get_group_ids()` runs a **Union-Find** algorithm over `patient_id` and `lesion_id` so that any images sharing a lesion or patient are placed into the same group.
* `grouped_split()` uses `GroupShuffleSplit` twice (first to separate the 15% test set, then to separate the 15% validation set from the remaining 85%) and asserts **zero group overlap** between train, validation, and test.

### Step 2: Preprocessing & Augmentation (`ml/skin_cancer/preprocess.py`)
* **Conversion & Resize**: Every image is converted to RGB (`pil_to_rgb`) and resized to **224 × 224** (`config/skin_cancer.json`).
* **Training-only Augmentation**:
  * `RandomHorizontalFlip()`
  * `RandomVerticalFlip()`
  * `RandomRotation(15)` (up to ±15 degrees)
  * `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)`
* **Validation / Test**: No augmentation; only resize + tensor conversion + normalization.
* **Normalization**: Standard ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).

### Step 3: ResNet-18 Training & Class Imbalance Handling (`ml/skin_cancer/train.py`)
* **Backbone**: `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` with `model.fc` replaced by `nn.Linear(512, 7)`.
* **CPU-Friendly Configuration** (`config/skin_cancer.json`):
  * `freeze_backbone: true` (only the final 7-class linear head `model.fc` is updated; convolutional layers stay frozen).
  * `epochs: 5`, `batch_size: 32`, `learning_rate: 0.001`, optimizer `AdamW`.
* **Class Weighting Strategies** (`CrossEntropyLoss(weight=...)`):
  * `inverse_frequency`: $w_c = \frac{N}{K \cdot n_c}$ — gives very high weight to rare classes.
  * `sqrt_inverse_frequency`: $w_c = \frac{N}{\sqrt{n_c} \sum_j \sqrt{n_j}}$ — softens the penalty on rare classes.

| Class | Train Count | `inverse_frequency` Weight | `sqrt_inverse_frequency` Weight |
| :--- | :---: | :---: | :---: |
| `akiec` | 230 | 4.3398 | 2.5960 |
| `bcc` | 348 | 2.8682 | 2.1105 |
| `bkl` | 773 | 1.2913 | 1.4161 |
| `df` | 93 | 10.7327 | 4.0825 |
| `mel` | 759 | 1.3151 | 1.4291 |
| `nv` | 4,679 | 0.2133 | 0.5756 |
| `vasc` | 105 | 9.5061 | 3.8422 |

* **Checkpointing**: Saves `ham10000_resnet18.pt` whenever `validation_loss` improves.

#### ResNet-18 Training Loss History (`training_history.csv`)

| Epoch | Training Loss | Validation Loss | Best Checkpoint? |
| :---: | :---: | :---: | :---: |
| 1 | 1.6801 | 1.7217 | Yes |
| 2 | 1.4165 | 1.2506 | Yes |
| 3 | 1.3621 | 1.3889 | No |
| **4** | **1.2731** | **1.1189** | **Yes (Best)** |
| 5 | 1.2223 | 1.3405 | No |

### Step 4: Embedding Extraction & Out-of-Fold Stacking (`ml/skin_cancer/ensemble.py`)
1. **Feature Extraction**: The final classification layer is removed from the best ResNet-18 checkpoint to extract **512-dimensional embeddings** for every train and validation image (`ham10000_train_validation_embeddings.npz`).
2. **Base Embedding Classifiers**:
   * **Random Forest**: `n_estimators=300`, `class_weight="balanced"`.
   * **XGBoost**: `n_estimators=150`, `max_depth=5`, `learning_rate=0.05`, `objective="multi:softprob"`.
   * *(CatBoost is also supported when installed and compatible with the local Python toolchain; it was skipped in the current environment).*
3. **Lesion-Grouped Out-of-Fold (OOF) Stacking**:
   * `StratifiedGroupKFold` (`n_splits=5`, grouped by `lesion_id`) generates leakage-free OOF probability predictions across the training set.
   * A **Logistic Regression** meta-classifier (`max_iter=2000`, `class_weight="balanced"`) is trained on these concatenated OOF probabilities to combine Random Forest + XGBoost.
4. **Model Selection**: All candidate models (`cnn`, `random_forest`, `xgboost`, `stacking`) are compared on the **validation set** using **Macro F1-score**. The winner is saved in `model_selection.json`.

### Step 5: Explainability (`ml/skin_cancer/explain.py`)
* `generate_gradcam()` uses **Grad-CAM** on `model.layer4[-1]` (the last convolutional block of ResNet-18) to overlay a visual heatmap showing which regions of the lesion drove the CNN's prediction.
* Note: Grad-CAM always visualizes the ResNet-18 CNN, even when `stacking` is selected for final probability scoring.

### Step 6: Inference, Backend API & Frontend UI
* **Inference (`ml/skin_cancer/predict.py`)**:
  * Validates image format (**JPEG, PNG, WebP**) and resolution (**≤ 25 megapixels**).
  * Preprocesses the image (224×224, ImageNet normalization) and reads `model_selection.json`.
  * If `stacking` is selected, extracts ResNet-18 embeddings and runs `ham10000_embedding_stacking.joblib`.
* **Backend (`backend/app/routers/skin_cancer.py`)**:
  * Exposes `POST /api/skin-cancer/predict` protected by `get_current_user` (JWT).
  * Enforces a **10 MiB** upload limit.
  * By default, loads artifacts from `ml/skin_cancer/artifacts/experiments/phase2_class_weights/inverse_frequency_retry/artifacts` (overridable via `CLINIRISK_SKIN_CANCER_ARTIFACTS_DIR`).
* **Frontend (`frontend/skin-cancer.html`, `frontend/skin-cancer.js`)**:
  * Authenticates using `localStorage.getItem("clinirisk_token")`.
  * Displays an image preview, sends the `FormData` upload to `/api/skin-cancer/predict`, and renders the top predicted class ring + ranked probability bars for all 7 classes.

---

## 4. All Experimental Results (Exact Numbers)

### 4.1 Baseline Run — Validation Set Comparison (`n = 1,530`)

From `reports/skin_cancer/results/metrics_summary.json` (`inverse_frequency` weighting):

| Model | Accuracy | Macro Precision | Macro Recall | **Macro F1 (Selection Metric)** | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (ResNet-18 head) | 60.00% | 36.71% | 53.68% | **0.4063** | 0.6421 |
| `random_forest` (embeddings) | 72.61% | 47.04% | 43.30% | **0.4417** | 0.7287 |
| `xgboost` (embeddings) | **75.49%** | **53.96%** | 37.81% | **0.4275** | 0.7189 |
| **`stacking` (RF + XGB → LogReg)** | 66.54% | 41.70% | **61.80%** | **0.4536 (Selected)** | 0.7032 |

**Key takeaway:** `xgboost` has the highest raw accuracy (75.49%) mainly because it predicts the majority class `nv` very aggressively (96.71% recall on `nv`, 0.00% on `df`). `stacking` achieves the best **Macro F1 (0.4536)** and **Macro Recall (61.80%)**, meaning it detects rare/dangerous classes much more evenly.

#### Per-Class Validation Breakdown (Baseline `stacking` vs `cnn` vs `random_forest` vs `xgboost`)

| Class (Support) | `cnn` F1 | `random_forest` F1 | `xgboost` F1 | `stacking` Precision | `stacking` Recall | **`stacking` F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `akiec` (51) | 0.2656 | 0.2955 | 0.2571 | 0.2706 | 0.4510 | **0.3382** |
| `bcc` (69) | 0.4196 | 0.4865 | 0.4355 | 0.4141 | 0.5942 | **0.4881** |
| `bkl` (175) | 0.3776 | 0.4731 | 0.4746 | 0.5031 | 0.4571 | **0.4790** |
| `df` (8) | **0.1509** | 0.0000 | 0.0000 | 0.0652 | 0.7500 | 0.1200 |
| `mel` (174) | 0.3846 | **0.4740** | 0.3241 | 0.3833 | 0.5287 | 0.4444 |
| `nv` (1,032) | 0.7710 | 0.8629 | **0.8762** | 0.9429 | 0.7355 | 0.8263 |
| `vasc` (21) | 0.4746 | 0.5000 | **0.6250** | 0.3400 | 0.8095 | 0.4789 |

---

### 4.2 Phase 2 Experiments — Validation-Only Comparisons (`n = 1,530`)

To improve class balance without touching the test set, three isolated validation-only experiments were run on the saved splits:

| Experiment | Model | Accuracy | Macro Precision | Macro Recall | **Macro F1** | Weighted F1 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`inverse_frequency_retry`** *(default backend)* | **`stacking`** | 66.41% | 41.79% | **63.74%** | **0.4554** | 0.7012 | Best validation Macro F1 (`df` recall 87.5%, `vasc` recall 81.0%) |
| `sqrt_inverse_frequency` | `cnn` | 72.35% | 42.74% | 43.64% | 0.4232 | 0.7229 | Higher accuracy than `inverse_frequency` CNN (60.0%), but `df` F1 dropped to `0.0000` |
| `inverse_frequency_lesion_balanced` | `cnn` | 16.99% | 31.02% | 48.62% | 0.1913 | 0.1781 | Over-predicted rare classes (`nv` recall collapsed to 7.46%) |
| `inverse_frequency_lesion_balanced` | `stacking` | 66.41% | 41.79% | 63.74% | **0.4554** | 0.7012 | Embedding stacking matched `inverse_frequency_retry` |

---

### 4.3 Final Independent Test Set Evaluation (`n = 1,498`)

Two final test evaluations of the selected **`stacking`** model exist in the repository:
1. **Baseline Test Evaluation** (`reports/skin_cancer/results/metrics_summary.json`):
   * **Accuracy**: **63.55%** (`0.6355`)
   * **Macro Precision**: **39.94%** (`0.3994`)
   * **Macro Recall**: **52.27%** (`0.5227`)
   * **Macro F1**: **42.44%** (`0.4244`)
   * **Weighted F1**: **67.44%** (`0.6744`)

2. **Phase 2 Final Test Evaluation (`inverse_frequency_retry` stacking)** (`ml/skin_cancer/artifacts/experiments/phase2_final_test_evaluation/inverse_frequency_stacking/metrics_summary.json`):
   * **Accuracy**: **63.62%** (`0.6362`)
   * **Macro Precision**: **39.65%** (`0.3965`)
   * **Macro Recall**: **53.01%** (`0.5301`)
   * **Macro F1**: **42.43%** (`0.4243`)
   * **Weighted F1**: **67.34%** (`0.6734`)
   * **Integrity checks**: `split_group_leakage_detected: false`, `protected_files_unchanged: true`.

#### Per-Class Test Performance (Phase 2 `inverse_frequency_retry` Stacking, `n = 1,498`)

| Class | Test Support | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| `akiec` | 46 | 26.39% | 41.30% | 0.3220 |
| `bcc` | 97 | 52.63% | 51.55% | 0.5208 |
| `bkl` | 151 | 39.02% | 42.38% | 0.4063 |
| `df` | 14 | 5.88% | 35.71% | 0.1010 |
| `mel` (Melanoma) | 180 | 32.68% | 46.67% | 0.3844 |
| `nv` (Nevi) | 994 | 92.05% | 72.23% | 0.8095 |
| `vasc` | 16 | 28.89% | 81.25% | 0.4262 |
| **Macro Avg** | **1,498** | **39.65%** | **53.01%** | **0.4243** |
| **Weighted Avg** | **1,498** | **73.52%** | **63.62%** | **0.6734** |

#### Test Set Confusion Matrix (Phase 2 `inverse_frequency_retry` Stacking, `n = 1,498`)

Rows = **True Label**, Columns = **Predicted Label**:

| True \ Pred | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`akiec`** | **19** | 3 | 12 | 6 | 4 | 2 | 0 | 46 |
| **`bcc`** | 6 | **50** | 11 | 12 | 9 | 2 | 7 | 97 |
| **`bkl`** | 21 | 7 | **64** | 14 | 28 | 15 | 2 | 151 |
| **`df`** | 1 | 0 | 1 | **5** | 2 | 5 | 0 | 14 |
| **`mel`** | 14 | 10 | 26 | 4 | **84** | 36 | 6 | 180 |
| **`nv`** | 11 | 24 | 50 | 44 | 130 | **718** | 17 | 994 |
| **`vasc`** | 0 | 1 | 0 | 0 | 0 | 2 | **13** | 16 |

---

## 5. Key Insights & Limitations Observed

1. **Frozen Backbone Trade-off**: Freezing ResNet-18 (`freeze_backbone: true`) makes training fast on CPU (5 epochs), but limits how well the visual features adapt to dermoscopy textures—explaining why Macro F1 plateaus around **0.42–0.46** on 7-class classification.
2. **Accuracy vs. Macro F1**: `xgboost` achieves **75.49%** validation accuracy vs. **66.41%–66.54%** for `stacking`, yet `stacking` is selected because `xgboost` misses rare classes (`df` F1 = 0.00, `mel` recall = 23.6%), whereas `stacking` balances sensitivity across all 7 classes (`mel` recall = 52.3% on val / 46.7% on test, `vasc` recall = 81.0% on val / 81.25% on test).
3. **Common Confusions**: In the test confusion matrix, `nv` (benign nevi) is most often confused with `mel` (130 cases) and `bkl` (50 cases), while `mel` (melanoma) is most often confused with `nv` (36 cases) and `bkl` (26 cases).
4. **Next Steps for Higher Performance (GPU)**: Unfreezing the ResNet-18 backbone (`freeze_backbone: false`), training for more epochs with a lower learning rate (e.g., `1e-4`), and installing CatBoost in the active environment would allow end-to-end fine-tuning of dermoscopic features.
