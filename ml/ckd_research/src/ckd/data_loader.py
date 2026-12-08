"""Loading, schema validation, and non-destructive CKD data cleaning."""

from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "age",
    "bp",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
]
CATEGORICAL_FEATURES = [
    "sg",
    "al",
    "su",
    "rbc",
    "pc",
    "pcc",
    "ba",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]
CATEGORICAL_DOMAINS = {
    "sg": frozenset({"1.005", "1.010", "1.015", "1.020", "1.025"}),
    "al": frozenset({"0", "1", "2", "3", "4", "5"}),
    "su": frozenset({"0", "1", "2", "3", "4", "5"}),
    "rbc": frozenset({"normal", "abnormal"}),
    "pc": frozenset({"normal", "abnormal"}),
    "pcc": frozenset({"present", "notpresent"}),
    "ba": frozenset({"present", "notpresent"}),
    "htn": frozenset({"yes", "no"}),
    "dm": frozenset({"yes", "no"}),
    "cad": frozenset({"yes", "no"}),
    "appet": frozenset({"good", "poor"}),
    "pe": frozenset({"yes", "no"}),
    "ane": frozenset({"yes", "no"}),
}
TARGET_COLUMN = "class"
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXPECTED_COLUMNS = set(FEATURE_COLUMNS + [TARGET_COLUMN])
MISSING_TOKENS = {"", "?", "nan", "na", "none", "null"}


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize strings, correct numeric types, and validate the CKD schema."""
    data = frame.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names after normalization: {duplicates}")

    missing_columns = EXPECTED_COLUMNS - set(data.columns)
    extra_columns = set(data.columns) - EXPECTED_COLUMNS
    if missing_columns or extra_columns:
        raise ValueError(
            "Unexpected CKD schema: "
            f"missing columns={sorted(missing_columns)}, "
            f"extra columns={sorted(extra_columns)}"
        )
    data = data[FEATURE_COLUMNS + [TARGET_COLUMN]]

    for column in data.columns:
        values = data[column].astype("string").str.strip().str.lower()
        data[column] = values.mask(values.isin(MISSING_TOKENS), pd.NA)

    for column in NUMERIC_FEATURES:
        original = data[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            examples = original[invalid].drop_duplicates().head(5).tolist()
            raise ValueError(
                f"Invalid numeric values in {column!r}: {examples}"
            )
        data[column] = numeric.astype(float)

    for column in ("sg", "al", "su"):
        original = data[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            examples = original[invalid].drop_duplicates().head(5).tolist()
            raise ValueError(
                f"Invalid ordinal-category values in {column!r}: {examples}"
            )
        if column == "sg":
            data[column] = numeric.map(
                lambda value: f"{value:.3f}" if pd.notna(value) else pd.NA
            ).astype("string")
        else:
            non_integer = numeric.notna() & (numeric % 1 != 0)
            if non_integer.any():
                examples = original[non_integer].drop_duplicates().head(5).tolist()
                raise ValueError(
                    f"Non-integer ordinal values in {column!r}: {examples}"
                )
            data[column] = numeric.map(
                lambda value: str(int(value)) if pd.notna(value) else pd.NA
            ).astype("string")

    class_aliases = {
        "ckd": "ckd",
        "chronic kidney disease": "ckd",
        "notckd": "notckd",
        "not ckd": "notckd",
        "not-ckd": "notckd",
        "no ckd": "notckd",
    }
    data[TARGET_COLUMN] = data[TARGET_COLUMN].map(
        lambda value: class_aliases.get(value, value) if pd.notna(value) else pd.NA
    ).astype("string")
    invalid_classes = set(data[TARGET_COLUMN].dropna().unique()) - {"ckd", "notckd"}
    if invalid_classes:
        raise ValueError(f"Unexpected target labels: {sorted(invalid_classes)}")

    for column in CATEGORICAL_FEATURES:
        values = data[column].astype(object)
        data[column] = values.where(pd.notna(values), np.nan)

    return data


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV while preserving missing tokens for explicit normalization."""
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    return clean_dataset(frame)


def remove_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove only complete duplicate rows and return the number removed."""
    duplicate_count = int(frame.duplicated(keep="first").sum())
    return frame.drop_duplicates(keep="first").copy(), duplicate_count


def target_to_binary(target: pd.Series) -> pd.Series:
    """Map CKD to 1 and non-CKD to 0 without silently accepting other labels."""
    mapping = {"ckd": 1, "notckd": 0}
    encoded = target.map(mapping)
    if encoded.isna().any():
        raise ValueError("Target contains missing or unsupported CKD labels.")
    return encoded.astype("int8")


def default_raw_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "raw" / "ckd.csv"
