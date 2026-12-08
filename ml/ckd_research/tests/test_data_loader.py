from pathlib import Path

import pandas as pd
import pytest

from ckd.data_loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_dataset,
    load_dataset,
    remove_exact_duplicates,
    target_to_binary,
)
from ckd.explainability import _group_transformed_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_source_dataset_matches_verified_shape_and_classes():
    dataset = load_dataset(PROJECT_ROOT / "data" / "raw" / "ckd.csv")

    assert dataset.shape == (400, 25)
    assert len(NUMERIC_FEATURES) == 11
    assert len(CATEGORICAL_FEATURES) == 13
    assert dataset[TARGET_COLUMN].value_counts().to_dict() == {
        "ckd": 250,
        "notckd": 150,
    }
    assert int(dataset.isna().sum().sum()) == 1012


def test_normalization_handles_whitespace_and_invalid_numbers_are_explicit():
    raw = pd.read_csv(
        PROJECT_ROOT / "data" / "raw" / "ckd.csv",
        dtype="string",
        keep_default_na=False,
    ).iloc[[0]].copy()
    raw.loc[raw.index[0], "class"] = " CKD "
    raw.loc[raw.index[0], "htn"] = " YES "

    cleaned = clean_dataset(raw)

    assert cleaned.loc[cleaned.index[0], "class"] == "ckd"
    assert cleaned.loc[cleaned.index[0], "htn"] == "yes"

    raw.loc[raw.index[0], "age"] = "not-a-number"
    with pytest.raises(ValueError, match="Invalid numeric values"):
        clean_dataset(raw)


def test_duplicate_removal_and_target_mapping():
    sample = pd.DataFrame(
        {
            "value": [1, 1, 2],
            "class": ["ckd", "ckd", "notckd"],
        }
    )

    deduplicated, count = remove_exact_duplicates(sample)

    assert count == 1
    assert len(deduplicated) == 2
    assert target_to_binary(pd.Series(["ckd", "notckd"])).tolist() == [1, 0]
    with pytest.raises(ValueError, match="unsupported"):
        target_to_binary(pd.Series(["unknown"]))


def test_shap_encoded_fields_group_back_to_raw_features():
    encoded = ["age", "missingindicator_age", "sg_1.010", "sg_1.015", "rbc_normal"]

    groups = _group_transformed_features(
        encoded, ["age", "sg", "rbc"]
    )

    assert groups == {
        "age": [0, 1],
        "sg": [2, 3],
        "rbc": [4],
    }
