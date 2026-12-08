# CKD raw dataset integrity report

**Audit date:** 2026-12-06  
**Scope:** Read-only verification of the CKD source CSV, its UCI provenance,
and its relationship to the project’s cleaned CSV. Neither dataset was
modified during this audit.

## Files and source

- **Raw file audited:** `ml/ckd_research/data/raw/ckd.csv`
- **Cleaned file compared:** `ml/ckd_research/data/processed/ckd_cleaned.csv`
- **Official source:** UCI Machine Learning Repository, dataset ID 336,
  [Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
- **Official CSV URL:** <https://archive.ics.uci.edu/static/public/336/data.csv>
- **UCI metadata API:** <https://archive.ics.uci.edu/api/dataset?id=336>
- **UCI DOI:** <https://doi.org/10.24432/C5G020>
- **Dataset citation:** Rubini, L., Soundarapandian, P., & Eswaran, P. (2015).
  *Chronic Kidney Disease*. UCI Machine Learning Repository.
- **UCI metadata:** 400 instances, 24 features, target column `class`, missing
  value marker `NaN`; creators are L. Rubini, P. Soundarapandian, and
  P. Eswaran. The UCI page states CC BY 4.0.
- **Raw-file SHA-256:**
  `0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694`

The raw file was downloaded again from UCI’s official CSV URL during this
audit. Its bytes and SHA-256 exactly match the project raw file. This verifies
the raw file as the current official UCI CSV, not merely as a file with
matching dimensions or class counts. The project originally selected this
UCI copy because the article’s D12 entry points to Kaggle and the Kaggle
dataset page identifies UCI as the data origin; the Kaggle archive itself was
not the downloaded project file.

## Checks

| # | Check | Expected value | Actual value | Status | Explanation |
|---:|---|---|---|:---:|---|
| 1 | Exact project raw file | `ml/ckd_research/data/raw/ckd.csv` | `ml/ckd_research/data/raw/ckd.csv`; 45,092 bytes; SHA-256 `0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694` | **PASS** | This is the raw file loaded by `default_raw_path()` in `src/ckd/data_loader.py`. |
| 2 | Provenance and source-content match | Authentic UCI CKD, repository ID 336 | UCI metadata identifies “Chronic Kidney Disease”, ID 336, 400 instances, 24 features, target `class`, DOI `10.24432/C5G020`. A fresh download from UCI’s official CSV URL is byte-for-byte identical to the project raw file; both hashes are the same. | **PASS** | Exact content and hash match against the official source is stronger provenance evidence than dimensions alone. The Kaggle D12 page is a reference/mirror, not the origin of the checked-in bytes. |
| 3 | Raw dimensions | 400 rows × 25 columns | 400 data rows × 25 columns (header excluded from row count) | **PASS** | The raw CSV agrees with UCI’s 400 instances and 24 predictors plus a class column. |
| 4 | Predictor/target schema | 24 predictors and one target, `class` | 24 predictors plus `class`; 11 numeric and 13 categorical predictors | **PASS** | Numeric: `age, bp, bgr, bu, sc, sod, pot, hemo, pcv, wbcc, rbcc`. Categorical: `sg, al, su, rbc, pc, pcc, ba, htn, dm, cad, appet, pe, ane`. Target: `class`. All expected names are present exactly once. |
| 5 | Target distribution | 250 CKD and 150 non-CKD | `ckd`: 250; `notckd`: 150; missing target: 0 | **PASS** | The positive CKD share is 62.5%; the remaining 37.5% are non-CKD. |
| 6 | Raw missing cells, before preprocessing | 1,012 | 1,012 cells, all represented by the raw token `NaN` | **PASS** | The cleaned file has 1,012 missing cells in the same row/column positions. |
| 7 | Exact duplicate rows in raw source | 0 expected for this source copy | 0 exact duplicate rows | **PASS** | Counted by comparing complete row tuples across all 25 raw columns. |
| 8 | Rows/columns removed or added during cleaning | 0 rows removed; 0 columns removed/added | Raw: 400 × 25; cleaned: 400 × 25. Same 25 column names, no additions or removals; column order differs. | **PASS** | No row deletion or column deletion/addition occurred. The cleaning code orders numeric predictors first, categorical predictors second, and `class` last. |
| 9 | Raw-to-clean content preservation | Same row order, values, and missingness after documented normalization | All 400 row positions align; 0 semantic cell mismatches after normalization; 0 missing-mask mismatches; missing count remains 1,012 | **PASS** | Every cleaned nonmissing value maps back to its corresponding raw value after the documented trim/case, numeric parsing, and ordinal formatting rules. No row was reordered. |
| 10 | Differences between raw and cleaned CSV | Only documented, non-destructive normalization | 2,808 nonmissing text cells have different serialization; 1,012 `NaN` missing tokens are written as empty CSV fields; columns are reordered | **PASS** | Details are listed below. No target, feature meaning, or observed value changed. |

## Raw-to-cleaned differences in detail

1. **Column order:** the raw source order is retained in the raw file. The
   cleaned file reorders columns to the preprocessing schema: 11 numeric
   predictors, 13 categorical predictors, then `class`. The exact column set
   is unchanged.
2. **Numeric serialization:** 2,615 nonmissing numeric cells are serialized
   as floats by the cleaning code (for example, `48` becomes `48.0`). Their
   numeric values are unchanged.
3. **Specific gravity formatting:** 190 nonmissing `sg` cells are formatted
   to three decimal places (for example, `1.02` becomes `1.020`). The numeric
   category is unchanged.
4. **Whitespace/case normalization:** three nonmissing cells are trimmed and
   lowercased: two `class` values with trailing tabs and one `dm` value with a
   leading tab. For example, `ckd\t` becomes `ckd`, and `\tno` becomes `no`.
   Their labels are unchanged.
5. **Missing-value representation:** the 1,012 raw `NaN` tokens are written
   as empty CSV fields in the cleaned file. Each missing value remains
   missing in the same row and column; no imputation has happened in
   `ckd_cleaned.csv`.

The total 2,808 is a count of nonmissing cells whose text representation
changed (2,615 numeric serializations + 190 `sg` formats + 3 trimmed
categorical/target cells). These are representation changes, not semantic
value changes.

## Conclusion and research suitability

**Conclusion: PASS — the project raw dataset is authentic to the UCI CKD
dataset (ID 336).** It has an exact byte-for-byte match to a fresh download
from UCI’s official CSV endpoint, and the independently checked schema,
class distribution, missingness, and duplicate count agree with the
repository metadata and expected values.

The raw file is suitable for the project’s **reproducible, exploratory CKD
classification research**. The cleaned file preserves the observations and
missingness while applying documented formatting and column-order changes.
The dataset is small (400 records), has substantial missingness (1,012 cells),
and represents one historical source; the current checks do not establish
external validity, clinical utility, or diagnostic safety. Model metrics
from it must not be presented as evidence that the system is clinically
reliable.
