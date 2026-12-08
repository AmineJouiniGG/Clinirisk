# CKD EDA summary

- Cleaned shape: 400 rows × 25 columns.
- Predictors: 11 numeric and 13 categorical.
- Target: `class`; class counts: `ckd` 250, `notckd` 150.
- Missing cells: 1012; missing values are not imputed in this saved dataset.
- Exact duplicate rows removed before training: 0.
- Numeric features with negative values are listed in `negative_numeric_values.csv`; unrecognized categorical values are listed in `unexpected_categories.csv`.
- The cleanup trims/case-normalizes strings and fixes types but does not apply speculative clinical cutoffs.
