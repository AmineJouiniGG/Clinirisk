# CKD dataset selection and verification

## Selection

**Selected dataset:** D12, “Chronic Kidney Dataset,” cited in the article as a
Kaggle dataset by Mansoor Iqbal (2017):
[Kaggle dataset page](https://www.kaggle.com/datasets/mansoordaku/ckdisease).
The Kaggle page's metadata describes 400 rows, a CKD/not-CKD target, and
25 features, and says the data originated from UCI. The public download
endpoint returned HTTP 404 in this environment. To avoid claiming an
unverified Kaggle download, the project uses the corresponding CSV from the
official [UCI CKD repository](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease).
The downloaded CSV can be reproduced from:
`https://archive.ics.uci.edu/static/public/336/data.csv`.

UCI's documentation says there are 24 predictors and one class variable
(25 columns in total), with missing values. Its dataset page provides the
original source citation and CC BY 4.0 license. Kaggle's D12 page also
acknowledges UCI as the source. The raw local file is
`data/raw/ckd.csv`.

## Candidate comparison

| Candidate | Evidence and reported size | Target and quality evidence | Decision |
|---|---|---|---|
| **D12 — Kaggle, mansoordaku/ckdisease** | Article Table 1: 400 rows, 25 attributes; Kaggle page: 400 rows, CKD/not-CKD target, 25 features. | The corresponding UCI original has 400 rows, 24 predictors + target, 1,012 missing cells, and no exact duplicate rows. Kaggle's page says data were taken from UCI. Kaggle download route was unavailable here (HTTP 404). | **Selected:** exact article dataset ID and compatible source; use its verified UCI original rather than an unverified Kaggle mirror. |
| D13 — Kaggle, abhia1999/chronic-kidney-disease | Article Table 1: 400 rows and 13 attributes; citation [38]. The Kaggle page says its source is UCI and describes a CKD classification target. | The article's reported dimensions and class order differ from D12; its row-level quality was not independently audited for this project. Kaggle page currently identifies a smaller distribution archive (5,742 bytes) but the download was not used. | Not selected: the article explicitly identifies D12 as the intended dataset; D13's feature set is smaller and may omit useful predictors. |
| UCI CKD original, repository ID 336 | Official repository: 400 instances, 24 features, and one class variable; 25 total columns. | Direct CSV was fetched and audited locally: 250 `ckd`, 150 `notckd`, 1,012 missing cells, no exact duplicate rows, all rows have 25 columns. License: CC BY 4.0. | Used as the reproducible source copy of D12 because Kaggle's own page says its data came from UCI and the Kaggle download endpoint was unavailable. |

The D13 record-count and attribute figures above are the article's reported
values, not a local audit. The data-selection decision is based on the
article's explicit D12 identification, documented origin, and verified
compatibility with the requested model methodology—not on record count alone.

## Verified raw structure

The original CSV has these 25 columns:

`age, bp, sg, al, su, rbc, pc, pcc, ba, bgr, bu, sc, sod, pot, hemo, pcv,
wbcc, rbcc, htn, dm, cad, appet, pe, ane, class`

There are 11 numeric predictors, 13 categorical predictors, and one categorical
target. The source's missing tokens are normalized to missing values for
analysis; the untouched raw copy is preserved. Values are not deleted simply
because they are missing.

## Reconciling the references

- The article calls D12 a 25-attribute dataset. UCI specifies `24 + class = 25`,
  while the presentation says “24 variables.” This is a count convention:
  24 predictors plus one target equals 25 dataset columns.
- The source confirms 250 `ckd` and 150 `notckd` records. The presentation's
  250 sick / 150 healthy counts are consistent with that, but its displayed
  “37.5% sick” is not: 250/400 is 62.5%. The remaining 37.5% are not-CKD.
- The article's D12 `150/250` distribution is unlabeled in the table; it
  appears to list the classes in the opposite order, not a different sample.

## Data-quality findings and handling

- **Missingness:** 1,012 missing cells across 10,000 cells. Median imputation
  is used for numeric features and most-frequent imputation for categorical
  features, fitted only on each training fold.
- **Duplicates:** zero complete duplicate rows in the original. The pipeline
  checks again and reports/removes exact full-row duplicates before splitting.
- **Types and text:** numeric fields are parsed as numeric; categorical values
  are whitespace-trimmed and lowercased; ordinal values (`sg`, `al`, `su`) are
  retained as categories. Unknown or invalid values raise/report errors rather
  than being silently re-labelled.
- **Encoding/scaling:** one-hot encoding is applied to categorical predictors;
  numeric predictors are standardized in the same leakage-safe pipeline.
- **Suspicious values:** EDA reports negative numeric observations and
  unexpected categorical values without inventing clinical cutoffs. The
  normalized dataset preserves all rows apart from exact duplicates.
- **Target:** `ckd` maps to 1 (positive) and `notckd` to 0. No identifier or
  target-derived field is present among predictors.

## Sources

1. Mahajan, P. et al. (2024). “A comparative evaluation of machine learning
   ensemble approaches for disease prediction using multiple datasets.”
   *Health and Technology*, 14, 597–613.
   [https://doi.org/10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w).
2. Iqbal, M. (2017). “Chronic kidney disease dataset.” Kaggle.
   [https://www.kaggle.com/datasets/mansoordaku/ckdisease](https://www.kaggle.com/datasets/mansoordaku/ckdisease).
3. Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). “Chronic Kidney
   Disease.” UCI Machine Learning Repository.
   [https://doi.org/10.24432/C5G020](https://doi.org/10.24432/C5G020).
   Licensed CC BY 4.0.
4. Pandit, A. K. (2020). “Chronic kidney disease.” Kaggle, the article's D13
   candidate.
   [https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease](https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease).
