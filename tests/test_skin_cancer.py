import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml.skin_cancer import ensemble
from ml.skin_cancer.download_ham10000 import DATASET_SLUG, download
from ml.skin_cancer.ensemble import (
    _make_oof_features,
    predict_embedding_model,
    train_embedding_ensembles,
)
from ml.skin_cancer.evaluate import evaluate_predictions
from ml.skin_cancer.evaluate_selected_test import evaluate_selected_test
from ml.skin_cancer.load_data import get_group_ids, grouped_split, load_ham10000
from ml.skin_cancer.main import prepare_training_config
from ml.skin_cancer.predict import predict_image
from ml.skin_cancer.preprocess import describe_preprocessing
from ml.skin_cancer.train import (
    CLASS_WEIGHTING_STRATEGIES,
    HAM10000_CLASS_ORDER,
    calculate_class_weights,
    calculate_lesion_balanced_sample_weights,
    calculate_training_class_weights,
)


def test_heldout_evaluator_refuses_existing_output_directory(tmp_path):
    output_dir = tmp_path / "existing-run"
    output_dir.mkdir()

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        evaluate_selected_test(
            tmp_path / "artifacts",
            tmp_path / "splits",
            output_dir,
        )


def test_class_weighting_strategies_are_normalized_and_ordered():
    counts = np.array([230, 348, 773, 93, 759, 4679, 105])
    total = counts.sum()
    expected_inverse = total / (len(counts) * counts)
    expected_sqrt = total / (
        np.sqrt(counts) * np.sqrt(counts).sum()
    )

    assert HAM10000_CLASS_ORDER == (
        "akiec",
        "bcc",
        "bkl",
        "df",
        "mel",
        "nv",
        "vasc",
    )
    assert CLASS_WEIGHTING_STRATEGIES == (
        "inverse_frequency",
        "sqrt_inverse_frequency",
    )
    for strategy, expected in (
        ("inverse_frequency", expected_inverse),
        ("sqrt_inverse_frequency", expected_sqrt),
    ):
        weights = calculate_class_weights(counts, strategy)
        assert np.allclose(weights, expected)
        assert np.isclose(np.average(weights, weights=counts), 1.0)


def test_class_weights_handle_missing_training_classes():
    counts = np.array([4, 0, 2, 0])

    for strategy in CLASS_WEIGHTING_STRATEGIES:
        weights = calculate_class_weights(counts, strategy)
        assert np.isfinite(weights).all()
        assert np.isclose(np.average(weights, weights=counts), 1.0)


def test_training_weights_use_only_training_labels():
    train_label_ids = np.array([0, 0, 1, 2, 2, 2])
    validation_label_ids = np.array([3, 3, 3, 3])
    test_label_ids = np.array([6, 6, 6, 6, 6])

    counts, weights = calculate_training_class_weights(
        train_label_ids,
        HAM10000_CLASS_ORDER,
        "sqrt_inverse_frequency",
    )

    assert counts.tolist() == [2, 1, 3, 0, 0, 0, 0]
    combined_counts = np.bincount(
        np.concatenate([train_label_ids, validation_label_ids, test_label_ids]),
        minlength=len(HAM10000_CLASS_ORDER),
    )
    assert not np.array_equal(counts, combined_counts)
    assert np.isclose(np.average(weights, weights=counts), 1.0)


def test_lesion_balanced_sample_weights_balance_classes_and_lesions():
    labels = np.array([0, 0, 0, 0, 1, 1])
    groups = np.array(["lesion-a", "lesion-a", "lesion-a", "lesion-b", "lesion-c", "lesion-c"])

    weights = calculate_lesion_balanced_sample_weights(labels, groups)

    assert np.isclose(weights.sum(), len(labels))
    assert np.isclose(weights[labels == 0].sum(), weights[labels == 1].sum())
    assert np.isclose(weights[:3].sum(), weights[3])


def test_lesion_balanced_sample_weights_reject_mixed_diagnoses_per_lesion():
    with pytest.raises(ValueError, match="only one class"):
        calculate_lesion_balanced_sample_weights(
            np.array([0, 1]),
            np.array(["lesion-a", "lesion-a"]),
        )


def test_experiment_config_isolated_and_refuses_existing_outputs(tmp_path):
    baseline_config = {
        "artifacts_dir": "ml/skin_cancer/artifacts",
        "results_dir": "reports/skin_cancer/results",
        "figures_dir": "reports/skin_cancer/figures",
    }
    experiment_dir = tmp_path / "phase2" / "sqrt"
    split_dir = tmp_path / "saved_splits"

    run_config = prepare_training_config(
        baseline_config,
        experiment_dir=experiment_dir,
        class_weighting="sqrt_inverse_frequency",
        sampling_strategy="lesion_balanced",
        split_dir=split_dir,
        validation_only=True,
    )

    assert run_config["artifacts_dir"] == str(experiment_dir / "artifacts")
    assert run_config["results_dir"] == str(experiment_dir / "results")
    assert run_config["figures_dir"] == str(experiment_dir / "figures")
    assert run_config["split_dir"] == str(split_dir)
    assert run_config["sampling_strategy"] == "lesion_balanced"
    assert run_config["validation_only"] is True
    assert baseline_config["artifacts_dir"] == "ml/skin_cancer/artifacts"

    experiment_dir.mkdir(parents=True)
    (experiment_dir / "existing.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare_training_config(
            baseline_config,
            experiment_dir=experiment_dir,
            class_weighting="sqrt_inverse_frequency",
            sampling_strategy="lesion_balanced",
            split_dir=split_dir,
            validation_only=True,
        )


def test_download_uses_kagglehub_output_directory(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "kagglehub",
        SimpleNamespace(
            dataset_download=lambda slug, output_dir: calls.append((slug, output_dir))
        ),
    )
    destination = tmp_path / "ham10000"

    download(destination)

    assert destination.is_dir()
    assert calls == [(DATASET_SLUG, str(destination))]


def test_predict_rejects_missing_image_before_loading_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError, match="Image file does not exist"):
        predict_image(tmp_path / "missing.jpg", {})


def test_load_ham10000_matches_images(tmp_path):
    data_dir = tmp_path / "ham10000"
    data_dir.mkdir()
    for image_id in ["ISIC_001", "ISIC_002"]:
        (data_dir / f"{image_id}.jpg").touch()

    pd.DataFrame({
        "image_id": ["ISIC_001", "ISIC_002"],
        "dx": ["mel", "nv"],
        "patient_id": ["PAT_A", "PAT_B"],
        "lesion_id": ["LES_A", "LES_B"],
    }).to_csv(data_dir / "HAM10000_metadata.csv", index=False)

    frame = load_ham10000(data_dir)
    assert len(frame) == 2
    assert set(frame["dx"]) == {"mel", "nv"}
    assert frame["label_id"].notna().all()


def test_load_ham10000_rejects_missing_image(tmp_path):
    pd.DataFrame({
        "image_id": ["ISIC_MISSING"],
        "dx": ["mel"],
        "lesion_id": ["LES_A"],
    }).to_csv(tmp_path / "HAM10000_metadata.csv", index=False)

    with pytest.raises(RuntimeError, match="no matching image"):
        load_ham10000(tmp_path)


def test_grouped_split_keeps_patients_out_of_test(tmp_path):
    frame = pd.DataFrame({
        "image_id": [f"ISIC_{i:03d}" for i in range(12)],
        "dx": ["mel", "nv"] * 6,
        "patient_id": [f"PAT_{i // 2}" for i in range(12)],
        "lesion_id": [f"LES_{i}" for i in range(12)],
    })
    train_idx, validation_idx, test_idx = grouped_split(
        frame.assign(
            label=pd.Categorical(frame["dx"]),
        ).assign(
            label_id=lambda df: df["label"].cat.codes,
        ),
        seed=42,
        test_fraction=0.25,
        validation_fraction=0.25,
    )

    train_patients = set(frame.iloc[train_idx]["patient_id"])
    validation_patients = set(frame.iloc[validation_idx]["patient_id"])
    test_patients = set(frame.iloc[test_idx]["patient_id"])

    assert train_patients.isdisjoint(validation_patients)
    assert train_patients.isdisjoint(test_patients)
    assert validation_patients.isdisjoint(test_patients)


def test_group_ids_connect_patient_and_lesion_records():
    metadata = pd.DataFrame({
        "image_id": ["ISIC_1", "ISIC_2", "ISIC_3"],
        "patient_id": ["PAT_1", None, "PAT_2"],
        "lesion_id": ["LES_1", "LES_1", "LES_2"],
    })

    group_column, groups = get_group_ids(metadata)

    assert group_column == "patient_id+lesion_id"
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_oof_features_cover_all_rows_with_grouped_folds():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(3), 12)
    groups = np.arange(len(labels))
    features = rng.normal(size=(len(labels), 4))

    oof, fold_count = _make_oof_features(
        [("logistic_regression", LogisticRegression(max_iter=1000))],
        features,
        labels,
        groups,
        np.unique(labels),
        seed=42,
    )

    assert fold_count == 5
    assert oof.shape == (len(labels), 3)
    assert np.allclose(oof.sum(axis=1), 1.0)


def test_embedding_ensemble_uses_validation_for_model_scores(
    tmp_path,
    monkeypatch,
):
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(3), 15)
    groups = np.arange(len(labels))
    embeddings = rng.normal(size=(len(labels), 5))
    validation_labels = np.repeat(np.arange(3), 3)
    validation_embeddings = rng.normal(size=(len(validation_labels), 5))
    monkeypatch.setattr(
        ensemble,
        "_build_estimators",
        lambda classes, seed: [
            ("logistic_regression", LogisticRegression(max_iter=1000))
        ],
    )

    result = train_embedding_ensembles(
        embeddings,
        labels,
        groups,
        validation_embeddings,
        validation_labels,
        tmp_path,
    )
    probabilities = predict_embedding_model(
        "logistic_regression",
        result["models"],
        result["classes"],
        validation_embeddings,
    )
    stacked_probabilities = predict_embedding_model(
        "stacking",
        result["models"],
        result["classes"],
        validation_embeddings,
    )

    assert probabilities.shape == (len(validation_labels), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.allclose(stacked_probabilities.sum(axis=1), 1.0)
    assert (tmp_path / "embedding_model_scores.json").exists()


def test_preprocessing_description():
    description = describe_preprocessing(224)
    assert description["resize"] == [224, 224]
    assert "training_augmentation" in description
    assert description["validation_test_augmentation"] == "none"


def test_evaluation_writes_reports(tmp_path):
    output_dir = tmp_path / "results"
    result = evaluate_predictions(
        y_true=np.array([0, 1, 1, 0]),
        y_pred=np.array([0, 1, 0, 0]),
        class_names=["mel", "nv"],
        output_dir=output_dir,
    )
    assert (output_dir / "classification_report.csv").exists()
    assert (output_dir / "confusion_matrix.csv").exists()
    assert len(result["confusion_matrix"]) == 2
    assert "accuracy" in result["classification_report"]
    assert "macro avg" in result["classification_report"]
    assert "weighted avg" in result["classification_report"]
