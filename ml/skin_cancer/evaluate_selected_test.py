"""One-time held-out evaluation of a model selected using validation data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.skin_cancer.ensemble import predict_embedding_model
from ml.skin_cancer.evaluate import evaluate_predictions
from ml.skin_cancer.load_data import get_group_ids
from ml.skin_cancer.train import (
    HAM10000_CLASS_ORDER,
    HAM10000ImageDataset,
    _extract_embeddings,
    _predict,
    _read_saved_split,
    _write_predictions,
)

ALLOWED_MODELS = {"cnn", "random_forest", "xgboost", "catboost", "stacking"}
EXPECTED_SPLIT_SHA256 = {
    "train": "804e9957edf6c2b1c556d954dfcd00abb705f5d99a5d6ce2b1e06f6802ee12cf",
    "validation": "7529e65236d7a1d15ee11c34b276d7d90b98ed9961cc455f6cb7a07322d7b152",
    "test": "b357437be318f5be0197e1dd357c48dde1da91520c3f1a02741b5536aec3565e",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_paths(root: Path, artifacts_dir: Path, split_dir: Path) -> list[Path]:
    inverse_retry = artifacts_dir.parent
    sampler_artifacts = (
        root
        / "ml"
        / "skin_cancer"
        / "artifacts"
        / "experiments"
        / "phase2_weighted_sampler"
        / "inverse_frequency_lesion_balanced"
        / "artifacts"
    )
    sqrt_artifacts = (
        root
        / "ml"
        / "skin_cancer"
        / "artifacts"
        / "experiments"
        / "phase2_class_weights"
        / "sqrt_inverse_frequency"
        / "artifacts"
    )
    candidates = [
        *(split_dir / f"{name}.csv" for name in ("train", "validation", "test")),
        root / "ml" / "skin_cancer" / "artifacts" / "ham10000_resnet18.pt",
        root / "ml" / "skin_cancer" / "artifacts" / "model_selection.json",
        root / "reports" / "skin_cancer" / "results" / "metrics_summary.json",
        artifacts_dir / "ham10000_resnet18.pt",
        artifacts_dir / "model_selection.json",
        inverse_retry / "results" / "metrics_summary.json",
        sampler_artifacts / "ham10000_resnet18.pt",
        sampler_artifacts / "model_selection.json",
        sampler_artifacts.parent / "results" / "metrics_summary.json",
        sqrt_artifacts / "ham10000_resnet18.pt",
        sqrt_artifacts / "model_selection.json",
        sqrt_artifacts.parent / "results" / "metrics_summary.json",
    ]
    return [path for path in candidates if path.is_file()]


def evaluate_selected_test(
    artifacts_dir: Path,
    split_dir: Path,
    output_dir: Path,
) -> dict:
    artifacts_dir = artifacts_dir.resolve()
    split_dir = split_dir.resolve()
    output_dir = output_dir.resolve()
    root = Path(__file__).resolve().parents[2]
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing evaluation directory: {output_dir}"
        )

    selection_path = artifacts_dir / "model_selection.json"
    preprocessing_path = artifacts_dir / "preprocessing.json"
    checkpoint_path = artifacts_dir / "ham10000_resnet18.pt"
    test_split_path = split_dir / "test.csv"
    for required in (
        selection_path,
        preprocessing_path,
        checkpoint_path,
        split_dir / "train.csv",
        split_dir / "validation.csv",
        test_split_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required evaluation input is missing: {required}")

    with selection_path.open(encoding="utf-8") as file:
        selection = json.load(file)
    if (
        selection.get("selection_split") != "validation"
        or selection.get("selection_metric") != "macro_f1"
        or selection.get("selected_model") not in ALLOWED_MODELS
    ):
        raise ValueError(
            "The selected model must be an allowed model chosen by validation macro-F1."
        )
    selected_model = selection["selected_model"]

    with preprocessing_path.open(encoding="utf-8") as file:
        preprocessing = json.load(file)
    label_to_id = preprocessing.get("label_to_id", {})
    if label_to_id != {
        label: index for index, label in enumerate(HAM10000_CLASS_ORDER)
    }:
        raise ValueError("Saved preprocessing class order does not match HAM10000.")

    protected_paths = _protected_paths(
        root,
        artifacts_dir,
        split_dir,
    )
    hashes_before = {str(path): _sha256(path) for path in protected_paths}
    for split_name, expected_hash in EXPECTED_SPLIT_SHA256.items():
        actual_hash = _sha256(split_dir / f"{split_name}.csv")
        if actual_hash != expected_hash:
            raise ValueError(
                f"The saved {split_name} split does not match the recorded SHA-256."
            )
    frames = [
        _read_saved_split(split_dir / f"{name}.csv", HAM10000_CLASS_ORDER)
        for name in ("train", "validation", "test")
    ]
    if any(frame["lesion_id"].isna().any() for frame in frames):
        raise ValueError("A saved split contains a missing lesion_id.")
    combined = pd.concat(frames, ignore_index=True)
    _, group_ids = get_group_ids(combined)
    boundaries = np.cumsum([len(frame) for frame in frames])
    groups = np.split(group_ids, boundaries[:-1])
    if any(
        set(groups[left]).intersection(groups[right])
        for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError("Saved splits contain overlapping patient/lesion groups.")

    checkpoint_path = artifacts_dir / "ham10000_resnet18.pt"
    try:
        import joblib
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from torchvision import models
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch, torchvision, and joblib are required for held-out evaluation."
        ) from exc

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if (
        checkpoint.get("architecture") != "resnet18"
        or tuple(checkpoint.get("class_names", ())) != HAM10000_CLASS_ORDER
    ):
        raise ValueError("Checkpoint architecture or class order is inconsistent.")
    class_count = len(HAM10000_CLASS_ORDER)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, class_count)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    test_frame = frames[2]
    test_dataset = HAM10000ImageDataset(
        test_frame,
        int(preprocessing["resize"][0]),
        augment=False,
    )
    config = checkpoint.get("config", {})
    batch_size = int(config.get("batch_size", 32))
    if selected_model == "cnn":
        loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        labels, probabilities = _predict(model, loader, device)
    else:
        embeddings, labels = _extract_embeddings(
            model,
            test_dataset,
            batch_size,
            0,
            device,
        )
        if selected_model == "stacking":
            model_path = artifacts_dir / "ham10000_embedding_stacking.joblib"
            ensemble = joblib.load(model_path)
            probabilities = predict_embedding_model(
                selected_model,
                ensemble["estimators"],
                ensemble["classes"],
                embeddings,
            )
        else:
            model_path = artifacts_dir / f"ham10000_{selected_model}.joblib"
            estimator = joblib.load(model_path)
            class_ids = np.arange(class_count)
            probabilities = predict_embedding_model(
                selected_model,
                {selected_model: estimator},
                class_ids,
                embeddings,
            )

    if not np.array_equal(labels, test_frame["label_id"].to_numpy()):
        raise ValueError("Evaluation loader labels do not match test split order.")
    predictions = probabilities.argmax(axis=1)
    output_dir.mkdir(parents=True, exist_ok=False)
    model_results = output_dir / "results" / selected_model
    result = evaluate_predictions(
        labels,
        predictions,
        HAM10000_CLASS_ORDER,
        model_results,
    )
    _write_predictions(
        model_results / "predictions.csv",
        test_frame,
        labels,
        predictions,
        HAM10000_CLASS_ORDER,
    )

    hashes_after = {
        str(path): _sha256(path)
        for path in _protected_paths(root, artifacts_dir, split_dir)
    }
    protected_unchanged = hashes_before == hashes_after
    summary = {
        "evaluation_split": "test",
        "selected_model": selected_model,
        "selection_split": selection["selection_split"],
        "selection_metric": selection["selection_metric"],
        "validation_macro_f1": selection.get("validation_macro_f1"),
        "test_metrics": result["classification_report"],
        "confusion_matrix": result["confusion_matrix"],
        "class_order": list(HAM10000_CLASS_ORDER),
        "test_rows": len(test_frame),
        "split_group_leakage_detected": False,
        "protected_files_unchanged": protected_unchanged,
        "protected_file_sha256_before": hashes_before,
        "protected_file_sha256_after": hashes_after,
    }
    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not protected_unchanged:
        raise RuntimeError("A protected checkpoint, metric, metadata, or split changed.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate_selected_test(
        args.artifacts_dir,
        args.split_dir,
        args.output_dir,
    )
    print(json.dumps({
        "selected_model": summary["selected_model"],
        "test_rows": summary["test_rows"],
        "protected_files_unchanged": summary["protected_files_unchanged"],
        "macro_f1": summary["test_metrics"]["macro avg"]["f1-score"],
    }, indent=2))


if __name__ == "__main__":
    main()
