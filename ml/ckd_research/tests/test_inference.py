import json
from pathlib import Path

import joblib
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from ckd.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    target_to_binary,
)
from ckd.inference import load_model_bundle, predict_record, validate_record
from ckd.preprocessing import build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "examples" / "inference_sample.json"


def _saved_test_bundle(tmp_path):
    data = load_dataset(PROJECT_ROOT / "data" / "raw" / "ckd.csv")
    features = data[FEATURE_COLUMNS]
    target = target_to_binary(data[TARGET_COLUMN])
    model = Pipeline(
        [
            ("preprocessing", build_preprocessor()),
            ("classifier", DummyClassifier(strategy="prior")),
        ]
    ).fit(features, target)
    path = tmp_path / "model_bundle.joblib"
    joblib.dump(
        {
            "selected_model_name": "Dummy",
            "selected_model": model,
            "feature_columns": FEATURE_COLUMNS,
            "positive_class": "ckd",
        },
        path,
    )
    return load_model_bundle(path)


def _sample_record():
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def test_standalone_inference_loads_bundle_and_predicts_without_training_data(
    tmp_path,
):
    bundle = _saved_test_bundle(tmp_path)

    result = predict_record(_sample_record(), bundle)

    assert result["predicted_class"] in {"ckd", "notckd"}
    assert 0 <= result["ckd_probability"] <= 1
    assert result["model"] == "Dummy"
    assert "not a medical diagnosis" in result["notice"]


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (lambda record: record.pop("age"), ValueError, "missing predictors"),
        (lambda record: record.update({"subject_id": "x"}), ValueError, "unexpected"),
        (lambda record: record.update({"bu": None}), ValueError, "must not be missing"),
        (
            lambda record: record.update({"rbc": "unknown"}),
            ValueError,
            "Invalid category",
        ),
        (lambda record: record.update({"age": "48"}), TypeError, "numeric value"),
    ],
)
def test_inference_rejects_invalid_record(change, error, message):
    record = _sample_record()
    change(record)

    with pytest.raises(error, match=message):
        validate_record(record)


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("age", 48.0, TypeError, "must be an integer"),
        ("age", 0, ValueError, "between 1 and 120"),
        ("age", 121, ValueError, "between 1 and 120"),
        ("bp", 0, ValueError, "greater than zero"),
        ("bp", -1, ValueError, "greater than zero"),
        ("bgr", float("nan"), ValueError, "must not be missing"),
        ("bu", float("inf"), ValueError, "finite"),
        ("al", -1, ValueError, "between 0 and 5"),
        ("al", 6, ValueError, "between 0 and 5"),
        ("al", 1.0, TypeError, "integer from 0 to 5"),
        ("su", -1, ValueError, "between 0 and 5"),
        ("su", 6, ValueError, "between 0 and 5"),
        ("su", 1.0, TypeError, "integer from 0 to 5"),
        ("sg", 1.03, ValueError, "Invalid category"),
        ("pc", "unknown", ValueError, "Invalid category"),
    ],
)
def test_inference_rejects_values_outside_the_api_contract(
    field, value, error, message
):
    record = _sample_record()
    record[field] = value

    with pytest.raises(error, match=message):
        validate_record(record)


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("age", 1, 1.0),
        ("age", 120, 120.0),
        ("al", 0, "0"),
        ("al", 5, "5"),
        ("su", 0, "0"),
        ("su", 5, "5"),
    ],
)
def test_inference_accepts_supported_numeric_boundaries(field, value, expected):
    record = _sample_record()
    record[field] = value

    validated = validate_record(record)

    assert validated.iloc[0][field] == expected


def test_model_bundle_rejects_incompatible_feature_schema(tmp_path):
    path = tmp_path / "invalid_bundle.joblib"
    joblib.dump(
        {
            "selected_model_name": "invalid",
            "selected_model": object(),
            "feature_columns": ["age"],
            "positive_class": "ckd",
        },
        path,
    )

    with pytest.raises(ValueError, match="feature schema"):
        load_model_bundle(path)
