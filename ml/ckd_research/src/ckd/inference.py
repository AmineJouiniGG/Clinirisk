"""Strict, training-data-independent inference for the CKD model bundle."""

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ckd.data_loader import (
    CATEGORICAL_DOMAINS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MISSING_TOKENS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_dataset,
)
from ckd.evaluate import calculate_metrics, positive_probability

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "models" / "model_bundle.joblib"


def load_model_bundle(bundle_path: str | Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    path = Path(bundle_path)
    if not path.is_file():
        raise FileNotFoundError(f"CKD model bundle not found: {path}")

    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise ValueError("CKD model bundle must contain a dictionary.")
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Model bundle feature schema does not match the current 24-predictor schema."
        )
    model = bundle.get("selected_model")
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ValueError("Model bundle lacks a fitted probabilistic estimator.")
    if bundle.get("positive_class") != "ckd":
        raise ValueError("Model bundle does not identify CKD as its positive class.")
    return bundle


def validate_record(record: Mapping[str, Any]) -> pd.DataFrame:
    if not isinstance(record, Mapping):
        raise TypeError("Inference input must be a mapping of feature names to values.")
    if any(not isinstance(name, str) for name in record):
        raise TypeError("Inference predictor names must be strings.")

    provided = set(record)
    required = set(FEATURE_COLUMNS)
    missing_columns = sorted(required - provided)
    extra_columns = sorted(provided - required)
    if missing_columns or extra_columns:
        raise ValueError(
            "Input schema mismatch: "
            f"missing predictors={missing_columns}; unexpected fields={extra_columns}"
        )

    ordered = {name: record[name] for name in FEATURE_COLUMNS}
    for name in NUMERIC_FEATURES:
        value = ordered[name]
        if value is None or value is pd.NA or (
            _is_real_number(value)
            and math.isnan(float(value))
        ):
            raise ValueError(f"Predictor {name!r} must not be missing.")
        if not _is_real_number(value):
            raise TypeError(f"Predictor {name!r} must be a numeric value.")
        if not math.isfinite(float(value)):
            raise ValueError(f"Predictor {name!r} must be finite and non-missing.")
        if name == "age":
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise TypeError("Predictor 'age' must be an integer.")
            if not 1 <= int(value) <= 120:
                raise ValueError("Predictor 'age' must be between 1 and 120.")
        elif float(value) <= 0:
            raise ValueError(f"Predictor {name!r} must be greater than zero.")

    for name in CATEGORICAL_FEATURES:
        value = ordered[name]
        if value is None or value is pd.NA:
            raise ValueError(f"Predictor {name!r} must not be missing.")
        if name in {"al", "su"}:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise TypeError(f"Predictor {name!r} must be an integer from 0 to 5.")
            if not 0 <= int(value) <= 5:
                raise ValueError(f"Predictor {name!r} must be between 0 and 5.")
        elif name == "sg":
            if not _is_real_number(value):
                raise TypeError("Predictor 'sg' must be a numeric category.")
            if not math.isfinite(float(value)):
                raise ValueError("Predictor 'sg' must be finite and non-missing.")
            category = f"{float(value):.3f}"
            if category not in CATEGORICAL_DOMAINS[name]:
                raise ValueError(
                    f"Invalid category for 'sg': {value!r}. "
                    f"Expected one of: {', '.join(sorted(CATEGORICAL_DOMAINS[name]))}."
                )
        else:
            if not isinstance(value, str):
                raise TypeError(f"Predictor {name!r} must be a categorical string.")
            if value in MISSING_TOKENS:
                raise ValueError(f"Predictor {name!r} must not be missing.")
            if value not in CATEGORICAL_DOMAINS[name]:
                raise ValueError(
                    f"Invalid category for {name!r}: {value!r}. "
                    f"Expected one of: {', '.join(sorted(CATEGORICAL_DOMAINS[name]))}."
                )

    frame = pd.DataFrame([{**ordered, TARGET_COLUMN: "ckd"}])
    cleaned = clean_dataset(frame)[FEATURE_COLUMNS]
    for name, allowed in CATEGORICAL_DOMAINS.items():
        category = str(cleaned.iloc[0][name])
        if category not in allowed:
            expected = ", ".join(sorted(allowed))
            raise ValueError(
                f"Invalid category for {name!r}: {category!r}. "
                f"Expected one of: {expected}."
            )
    return cleaned


def _is_real_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def predict_record(
    record: Mapping[str, Any], bundle: Mapping[str, Any]
) -> dict[str, Any]:
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Model bundle feature schema does not match the current 24-predictor schema."
        )
    features = validate_record(record)
    model = bundle.get("selected_model")
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ValueError("Model bundle lacks a fitted probabilistic estimator.")

    prediction = int(model.predict(features)[0])
    if prediction not in (0, 1):
        raise ValueError(f"Estimator returned unsupported class label {prediction!r}.")
    probability = float(positive_probability(model, features)[0])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Estimator returned an invalid CKD probability.")
    return {
        "predicted_class": "ckd" if prediction == 1 else "notckd",
        "ckd_probability": probability,
        "model": bundle.get("selected_model_name", "selected"),
        "notice": "Research output, not a medical diagnosis.",
    }


def verify_saved_holdout(
    bundle_path: str | Path,
    features_path: str | Path,
    predictions_path: str | Path,
    metrics_path: str | Path,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be a finite non-negative number.")
    bundle = load_model_bundle(bundle_path)
    features_frame = pd.read_csv(features_path, dtype="string", keep_default_na=False)
    predictions_frame = pd.read_csv(predictions_path)
    if "source_row" not in features_frame or "source_row" not in predictions_frame:
        raise ValueError("Saved feature and prediction files must include source_row.")
    if features_frame["source_row"].tolist() != predictions_frame[
        "source_row"
    ].astype(str).tolist():
        raise ValueError("Saved features and predictions have different row ordering.")

    model_name = str(bundle["selected_model_name"])
    slug = model_name.lower().replace(" ", "_")
    predicted_column = f"predicted_{slug}"
    probability_column = f"probability_{slug}"
    required_prediction_columns = {
        "actual_class",
        predicted_column,
        probability_column,
    }
    if not required_prediction_columns.issubset(predictions_frame.columns):
        raise ValueError(
            "Saved prediction file is missing required columns: "
            f"{sorted(required_prediction_columns - set(predictions_frame.columns))}"
        )

    source_rows = features_frame.pop("source_row")
    if features_frame.columns.tolist() != FEATURE_COLUMNS:
        raise ValueError(
            "Saved holdout features do not match the expected 24 predictors in order."
        )
    if features_frame.empty:
        raise ValueError("Saved holdout feature file contains no records.")
    features_frame[TARGET_COLUMN] = "ckd"
    clean_features = clean_dataset(features_frame)[FEATURE_COLUMNS]

    model = bundle["selected_model"]
    final_model_path = Path(bundle_path).with_name("final_model.joblib")
    if not final_model_path.is_file():
        raise FileNotFoundError(f"Standalone final model not found: {final_model_path}")
    final_model = joblib.load(final_model_path)
    actual = predictions_frame["actual_class"].to_numpy(dtype=int)
    bundle_predicted = model.predict(clean_features).astype(int)
    bundle_probabilities = positive_probability(model, clean_features)
    predicted = final_model.predict(clean_features).astype(int)
    probabilities = positive_probability(final_model, clean_features)
    saved_predictions = predictions_frame[predicted_column].to_numpy(dtype=int)
    saved_probabilities = predictions_frame[probability_column].to_numpy(dtype=float)

    if not np.array_equal(bundle_predicted, predicted):
        raise ValueError("The bundle and standalone final model predict different classes.")
    if not np.allclose(
        bundle_probabilities, probabilities, rtol=0, atol=tolerance
    ):
        raise ValueError("The bundle and standalone final model return different probabilities.")
    if not np.array_equal(predicted, saved_predictions):
        raise ValueError("Reloaded model class predictions differ from saved predictions.")
    if not np.allclose(
        probabilities, saved_probabilities, rtol=0, atol=tolerance
    ):
        raise ValueError(
            "Reloaded model probabilities differ from saved probabilities "
            f"(tolerance={tolerance})."
        )

    metrics = calculate_metrics(actual, predicted, probabilities)
    saved_metrics = pd.read_csv(metrics_path)
    selected_rows = saved_metrics.loc[saved_metrics["model"] == model_name]
    if len(selected_rows) != 1:
        raise ValueError(
            f"Expected one saved metrics row for {model_name!r}; found {len(selected_rows)}."
        )
    saved_metric_row = selected_rows.iloc[0]
    for name, actual_value in metrics.items():
        saved_value = float(saved_metric_row[name])
        if not math.isclose(
            float(actual_value), saved_value, rel_tol=0, abs_tol=tolerance
        ):
            raise ValueError(
                f"Recomputed metric {name!r}={actual_value} differs from "
                f"saved value {saved_value} (tolerance={tolerance})."
            )

    return {
        "selected_model_name": model_name,
        "rows_verified": len(actual),
        "feature_count": len(FEATURE_COLUMNS),
        "source_rows_match": True,
        "class_predictions_match": True,
        "probabilities_match": True,
        "metrics_match": True,
        "standalone_final_model_matches": True,
        "max_probability_absolute_difference": float(
            np.max(np.abs(probabilities - saved_probabilities))
        ),
        "tolerance": tolerance,
        "metrics": metrics,
        "first_source_row": str(source_rows.iloc[0]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--input-json", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        bundle = load_model_bundle(args.bundle_path)
        with args.input_json.open(encoding="utf-8") as input_file:
            record = json.load(input_file)
        print(json.dumps(predict_record(record, bundle), indent=2))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
