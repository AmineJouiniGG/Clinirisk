import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from ckd import train
from ckd.evaluate import positive_probability
from ckd.inference import verify_saved_holdout
from ckd.preprocessing import build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET = PROJECT_ROOT / "data" / "raw" / "ckd.csv"


def test_training_persists_fold_metrics_environment_and_reproducible_predictions(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        train,
        "build_models",
        lambda: {
            "Dummy": Pipeline(
                [
                    ("preprocessing", build_preprocessor()),
                    ("classifier", DummyClassifier(strategy="prior")),
                ]
            )
        },
    )

    train.run_training(raw_path=RAW_DATASET, output_dir=tmp_path)

    folds = pd.read_csv(tmp_path / "reports" / "cv_fold_metrics.csv")
    assert folds["model"].tolist() == ["Dummy"] * train.CV_SPLITS
    assert folds["fold"].tolist() == list(range(1, train.CV_SPLITS + 1))
    assert folds["random_state"].tolist() == [train.RANDOM_STATE] * train.CV_SPLITS
    assert folds["cv_splits"].tolist() == [train.CV_SPLITS] * train.CV_SPLITS
    assert {"roc_auc", "recall_sensitivity", "specificity"}.issubset(folds.columns)

    environment = json.loads(
        (tmp_path / "reports" / "environment.json").read_text(encoding="utf-8")
    )
    assert environment["python_version"]
    assert environment["operating_system"]
    assert environment["execution_date_utc"]
    assert environment["git"]["branch"]
    assert environment["git"]["commit"]
    assert environment["dataset"]["sha256"]
    assert environment["random_seed"] == train.RANDOM_STATE
    assert environment["training_configuration"]["cv_splits"] == train.CV_SPLITS
    assert environment["split_audit"]["row_index_overlap_count"] == 0
    assert environment["split_audit"]["identical_predictor_rows_across_split"] == 0
    assert environment["packages"]["scikit-learn"]

    split_manifest = pd.read_csv(
        tmp_path / "data" / "processed" / "split_manifest.csv"
    )
    assert len(split_manifest) == 400
    assert split_manifest["split"].value_counts().to_dict() == {
        "train": 300,
        "test": 100,
    }

    bundle = joblib.load(tmp_path / "models" / "model_bundle.joblib")
    features = pd.read_csv(tmp_path / "data" / "processed" / "test_features.csv")
    predictions = pd.read_csv(
        tmp_path / "data" / "processed" / "test_predictions.csv"
    )
    assert np.array_equal(
        features["source_row"].to_numpy(),
        predictions["source_row"].to_numpy(),
    )
    assert np.array_equal(
        bundle["selected_model"].predict(features.drop(columns="source_row")),
        predictions["predicted_dummy"].to_numpy(),
    )
    assert np.allclose(
        positive_probability(
            bundle["selected_model"], features.drop(columns="source_row")
        ),
        predictions["probability_dummy"].to_numpy(),
    )
    verification = verify_saved_holdout(
        bundle_path=tmp_path / "models" / "model_bundle.joblib",
        features_path=tmp_path / "data" / "processed" / "test_features.csv",
        predictions_path=tmp_path / "data" / "processed" / "test_predictions.csv",
        metrics_path=tmp_path / "reports" / "test_metrics.csv",
    )
    assert verification["class_predictions_match"]
    assert verification["probabilities_match"]
    assert verification["metrics_match"]
    assert verification["standalone_final_model_matches"]
    assert (tmp_path / "reports" / "results.md").is_file()


def test_training_refuses_to_replace_existing_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train,
        "build_models",
        lambda: {"Dummy": DummyClassifier(strategy="prior")},
    )
    existing = tmp_path / "reports" / "cv_metrics.csv"
    existing.parent.mkdir(parents=True)
    existing.write_text("keep this result\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        train.run_training(raw_path=RAW_DATASET, output_dir=tmp_path)

    assert existing.read_text(encoding="utf-8") == "keep this result\n"
    assert not (tmp_path / "data" / "processed").exists()
