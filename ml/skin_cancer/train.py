"""Training and evaluation pipeline for HAM10000."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ml.skin_cancer.ensemble import (
    predict_embedding_model,
    train_embedding_ensembles,
)
from ml.skin_cancer.evaluate import evaluate_predictions
from ml.skin_cancer.load_data import (
    get_group_ids,
    grouped_split,
    load_ham10000,
)
from ml.skin_cancer.preprocess import (
    build_transform,
    describe_preprocessing,
    pil_to_rgb,
)

HAM10000_CLASS_ORDER = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_WEIGHTING_STRATEGIES = (
    "inverse_frequency",
    "sqrt_inverse_frequency",
)
SAMPLING_STRATEGIES = ("none", "lesion_balanced")


def calculate_class_weights(
    class_counts: np.ndarray,
    strategy: str = "inverse_frequency",
) -> np.ndarray:
    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("class_counts must be a non-empty one-dimensional array.")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("class_counts must contain finite, non-negative values.")

    sample_count = float(counts.sum())
    if sample_count == 0:
        raise ValueError("Cannot calculate class weights with no training samples.")
    if strategy not in CLASS_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unsupported class-weighting strategy {strategy!r}; "
            f"choose from {CLASS_WEIGHTING_STRATEGIES}."
        )

    safe_counts = np.maximum(counts, 1.0)
    if strategy == "inverse_frequency":
        weights = sample_count / (len(counts) * safe_counts)
    else:
        roots = np.sqrt(safe_counts)
        weights = sample_count / (roots * roots.sum())

    if np.any(counts == 0):
        weighted_mean = float(np.dot(counts, weights) / sample_count)
        if weighted_mean <= 0 or not np.isfinite(weighted_mean):
            raise ValueError("Unable to normalize class weights.")
        weights = weights / weighted_mean
    return weights


def calculate_training_class_weights(
    training_label_ids: np.ndarray,
    class_names: tuple[str, ...] | list[str],
    strategy: str,
) -> tuple[np.ndarray, np.ndarray]:
    label_ids = np.asarray(training_label_ids, dtype=np.int64)
    if label_ids.ndim != 1:
        raise ValueError("training_label_ids must be one-dimensional.")
    if np.any(label_ids < 0) or np.any(label_ids >= len(class_names)):
        raise ValueError("Training labels contain an out-of-range class index.")
    counts = np.bincount(label_ids, minlength=len(class_names))
    return counts, calculate_class_weights(counts, strategy)


def calculate_lesion_balanced_sample_weights(
    training_label_ids: np.ndarray,
    training_group_ids: np.ndarray,
) -> np.ndarray:
    labels = np.asarray(training_label_ids)
    groups = np.asarray(training_group_ids)
    if labels.ndim != 1 or groups.ndim != 1:
        raise ValueError("Training labels and group IDs must be one-dimensional.")
    if len(labels) == 0 or len(labels) != len(groups):
        raise ValueError("Training labels and group IDs must have equal non-zero length.")

    _, group_indices = np.unique(groups, return_inverse=True)
    group_sizes = np.bincount(group_indices)
    group_class_ids = np.empty(len(group_sizes), dtype=labels.dtype)
    for group_index in range(len(group_sizes)):
        group_labels = np.unique(labels[group_indices == group_index])
        if len(group_labels) != 1:
            raise ValueError(
                "Each lesion group must contain images from only one class."
            )
        group_class_ids[group_index] = group_labels[0]

    _, group_class_indices = np.unique(
        group_class_ids,
        return_inverse=True,
    )
    lesions_per_class = np.bincount(group_class_indices)
    weights = 1.0 / (
        lesions_per_class[group_class_indices[group_indices]]
        * group_sizes[group_indices]
    )
    weights *= len(weights) / weights.sum()
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Unable to calculate valid lesion-balanced sample weights.")
    return weights


def _read_saved_split(
    split_path: Path,
    class_names: tuple[str, ...],
) -> pd.DataFrame:
    frame = pd.read_csv(split_path)
    required = {"image_id", "dx", "image_path", "lesion_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Saved split {split_path} is missing columns: {sorted(missing)}"
        )
    if frame.empty or frame["image_id"].duplicated().any():
        raise ValueError(f"Saved split {split_path} is empty or has duplicate IDs.")
    if frame["dx"].isna().any():
        raise ValueError(f"Saved split {split_path} contains missing labels.")

    label_to_id = {label: index for index, label in enumerate(class_names)}
    labels = frame["dx"].astype(str)
    unknown = set(labels.unique()).difference(label_to_id)
    if unknown:
        raise ValueError(
            f"Saved split {split_path} contains unexpected labels: {sorted(unknown)}"
        )
    computed_ids = labels.map(label_to_id).to_numpy(dtype=np.int64)
    if "label_id" in frame:
        saved_ids = pd.to_numeric(frame["label_id"], errors="coerce").to_numpy()
        if not np.array_equal(saved_ids, computed_ids):
            raise ValueError(
                f"Saved label IDs in {split_path} do not match {class_names}."
            )

    frame["label"] = pd.Categorical(labels, categories=class_names)
    frame["label_id"] = computed_ids
    return frame


def _load_saved_train_validation_splits(
    split_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, str, np.ndarray, np.ndarray]:
    class_names = HAM10000_CLASS_ORDER
    train_frame = _read_saved_split(Path(split_dir) / "train.csv", class_names)
    validation_frame = _read_saved_split(
        Path(split_dir) / "validation.csv",
        class_names,
    )
    if set(train_frame["image_id"]).intersection(validation_frame["image_id"]):
        raise ValueError("Saved train and validation splits share image IDs.")

    combined = pd.concat([train_frame, validation_frame], ignore_index=True)
    group_column, groups = get_group_ids(combined)
    train_groups = groups[:len(train_frame)]
    validation_groups = groups[len(train_frame):]
    if set(train_groups).intersection(validation_groups):
        raise ValueError("Saved train and validation splits share lesion groups.")
    return (
        train_frame,
        validation_frame,
        group_column,
        train_groups,
        validation_groups,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HAM10000ImageDataset:
    def __init__(self, frame: pd.DataFrame, image_size: int, augment: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.transform = build_transform(image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = pil_to_rgb(Path(row["image_path"]))
        return self.transform(image), int(row["label_id"])


def _predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    labels = []
    probabilities = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def _extract_embeddings(model, dataset, batch_size: int, num_workers: int, device):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    feature_extractor = nn.Sequential(*list(model.children())[:-1]).to(device)
    feature_extractor.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    labels = []
    embeddings = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            features = feature_extractor(images.to(device)).flatten(start_dim=1)
            embeddings.append(features.cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(embeddings), np.concatenate(labels)


def _write_predictions(
    output_path: Path,
    frame: pd.DataFrame,
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names,
) -> None:
    pd.DataFrame({
        "image_id": frame["image_id"].to_numpy(),
        "true_label_id": labels,
        "true_label": [class_names[index] for index in labels],
        "predicted_label_id": predictions,
        "predicted_label": [class_names[index] for index in predictions],
    }).to_csv(output_path, index=False)


def _evaluate_model(
    name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    frame: pd.DataFrame,
    class_names,
    results_dir: Path,
) -> dict:
    predictions = probabilities.argmax(axis=1)
    output_dir = results_dir / name
    result = evaluate_predictions(
        y_true=y_true,
        y_pred=predictions,
        class_names=class_names,
        output_dir=output_dir,
    )
    _write_predictions(
        output_dir / "predictions.csv",
        frame,
        y_true,
        predictions,
        class_names,
    )
    return result["classification_report"]


def train_cnn(config: dict) -> Path:
    """Train the CNN, evaluate all models, and save reproducible artifacts."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, WeightedRandomSampler
        from torchvision import models
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch/torchvision is not installed. Run "
            "pip install -r ml/skin_cancer/requirements.txt"
        ) from exc

    seed = int(config["seed"])
    seed_everything(seed)
    split_dir_config = config.get("split_dir")
    validation_only = bool(config.get("validation_only", False))
    metadata = None
    test_frame = None
    if split_dir_config:
        if not validation_only:
            raise ValueError(
                "Using saved train/validation splits requires validation_only=true."
            )
        (
            train_frame,
            validation_frame,
            group_column,
            train_groups,
            validation_groups,
        ) = _load_saved_train_validation_splits(Path(split_dir_config))
        class_names = list(HAM10000_CLASS_ORDER)
        split_summary = {
            "train": {
                "rows": len(train_frame),
                "groups": int(pd.Series(train_groups).nunique()),
                "class_counts": {
                    str(label): int(count)
                    for label, count in train_frame["dx"].value_counts().items()
                },
            },
            "validation": {
                "rows": len(validation_frame),
                "groups": int(pd.Series(validation_groups).nunique()),
                "class_counts": {
                    str(label): int(count)
                    for label, count in validation_frame["dx"].value_counts().items()
                },
            },
        }
    else:
        if validation_only:
            raise ValueError(
                "validation_only mode requires saved train/validation split files."
            )
        root = Path(config["raw_data_dir"]).resolve()
        metadata = load_ham10000(root)
        train_idx, validation_idx, test_idx = grouped_split(
            metadata,
            seed=seed,
            test_fraction=float(config["test_fraction"]),
            validation_fraction=float(config["validation_fraction"]),
        )
        train_frame = metadata.iloc[train_idx].reset_index(drop=True)
        validation_frame = metadata.iloc[validation_idx].reset_index(drop=True)
        test_frame = metadata.iloc[test_idx].reset_index(drop=True)
        class_names = metadata["label"].cat.categories.tolist()
        if tuple(class_names) != HAM10000_CLASS_ORDER:
            raise ValueError(
                f"Unexpected HAM10000 class order: {class_names}"
            )
        group_column, groups = get_group_ids(metadata)
        train_groups = groups[train_idx]
        split_summary = {
            name: {
                "rows": len(indices),
                "groups": int(pd.Series(groups[indices]).nunique()),
                "class_counts": {
                    str(label): int(count)
                    for label, count in metadata.iloc[indices]["dx"]
                    .value_counts()
                    .items()
                },
            }
            for name, indices in (
                ("train", train_idx),
                ("validation", validation_idx),
                ("test", test_idx),
            )
        }
    label_to_id = {name: index for index, name in enumerate(class_names)}

    artifacts_dir = Path(config["artifacts_dir"])
    results_dir = Path(config["results_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    split_dir = artifacts_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_frames = [("train", train_frame), ("validation", validation_frame)]
    if test_frame is not None:
        split_frames.append(("test", test_frame))
    for name, frame in split_frames:
        frame.to_csv(split_dir / f"{name}.csv", index=False)

    image_size = int(config["image_size"])
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_dataset = HAM10000ImageDataset(train_frame, image_size, augment=True)
    train_evaluation_dataset = HAM10000ImageDataset(
        train_frame,
        image_size,
        augment=False,
    )
    validation_dataset = HAM10000ImageDataset(
        validation_frame,
        image_size,
        augment=False,
    )
    sampling_strategy = config.get("sampling_strategy", "none")
    if sampling_strategy not in SAMPLING_STRATEGIES:
        raise ValueError(
            f"sampling_strategy must be one of {SAMPLING_STRATEGIES}."
        )
    if sampling_strategy == "lesion_balanced":
        sample_weights = calculate_lesion_balanced_sample_weights(
            train_frame["label_id"].to_numpy(),
            train_groups,
        )
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
        )
        with (artifacts_dir / "sampling.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump({
                "strategy": sampling_strategy,
                "group_column": group_column,
                "training_rows": len(train_dataset),
                "training_lesion_groups": int(pd.Series(train_groups).nunique()),
                "weighted_random_sampler_replacement": True,
                "samples_per_epoch": len(train_dataset),
                "loss_class_weighting": config.get(
                    "class_weighting",
                    "inverse_frequency",
                ),
            }, handle, indent=2)
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_dataset = None
    test_loader = None
    if test_frame is not None:
        test_dataset = HAM10000ImageDataset(test_frame, image_size, augment=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

    class_count = len(class_names)
    class_weighting = config.get("class_weighting", "inverse_frequency")
    class_counts, class_weights = calculate_training_class_weights(
        train_frame["label_id"].to_numpy(),
        class_names,
        class_weighting,
    )
    missing_classes = [
        class_names[index]
        for index, count in enumerate(class_counts)
        if count == 0
    ]
    print(f"Class weighting strategy: {class_weighting}", flush=True)
    for class_name, count, weight in zip(class_names, class_counts, class_weights):
        print(
            f"Class weight {class_name}: count={count}, weight={weight:.8f}",
            flush=True,
        )
    if missing_classes:
        print(
            "WARNING: no training examples for classes "
            f"{missing_classes}; finite weights cannot teach these classes.",
            flush=True,
        )
    with (artifacts_dir / "class_weights.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump({
            "strategy": class_weighting,
            "class_order": class_names,
            "training_counts": {
                name: int(count)
                for name, count in zip(class_names, class_counts)
            },
            "weights": {
                name: float(weight)
                for name, weight in zip(class_names, class_weights)
            },
            "mean_sample_weight": float(
                np.dot(class_counts, class_weights) / class_counts.sum()
            ),
            "missing_classes": missing_classes,
        }, handle, indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, class_count)
    model = model.to(device)
    freeze_backbone = bool(config.get("freeze_backbone", False))
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.fc.parameters() if freeze_backbone else model.parameters(),
        lr=float(config["learning_rate"]),
    )

    checkpoint_path = artifacts_dir / "ham10000_resnet18.pt"
    best_validation_loss = float("inf")
    history = []
    for epoch in range(int(config["epochs"])):
        if freeze_backbone:
            model.eval()
            model.fc.train()
        else:
            model.train()
        train_loss_total = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item()) * len(labels)

        model.eval()
        validation_loss_total = 0.0
        with torch.inference_mode():
            for images, labels in validation_loader:
                images = images.to(device)
                labels = labels.to(device)
                loss = criterion(model(images), labels)
                validation_loss_total += float(loss.item()) * len(labels)

        training_loss = train_loss_total / len(train_dataset)
        validation_loss = validation_loss_total / len(validation_dataset)
        history.append({
            "epoch": epoch + 1,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
        })
        print(
            f"Epoch {epoch + 1}/{config['epochs']} "
            f"train_loss={training_loss:.4f} "
            f"validation_loss={validation_loss:.4f}",
            flush=True,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save({
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "architecture": "resnet18",
                "freeze_backbone": freeze_backbone,
                "class_count": class_count,
                "class_names": class_names,
                "label_to_id": label_to_id,
                "image_size": image_size,
                "config": config,
                "split_sizes": {
                    name: values["rows"] for name, values in split_summary.items()
                },
                "group_column": group_column,
                "best_validation_loss": validation_loss,
            }, checkpoint_path)

    pd.DataFrame(history).to_csv(artifacts_dir / "training_history.csv", index=False)
    with (artifacts_dir / "split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "seed": seed,
            "group_column": group_column,
            "splits": split_summary,
        }, handle, indent=2)
    if metadata is not None:
        metadata.to_csv(
            artifacts_dir / "ham10000_metadata_processed.csv",
            index=False,
        )
    with (artifacts_dir / "preprocessing.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        preprocessing = describe_preprocessing(image_size)
        json.dump({
            "architecture": "resnet18",
            **preprocessing,
            "label_to_id": label_to_id,
            "group_column": group_column,
            "seed": seed,
        }, handle, indent=2)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    validation_labels, cnn_validation_probabilities = _predict(
        model,
        validation_loader,
        device,
    )
    validation_reports = {
        "cnn": _evaluate_model(
            "cnn_validation",
            validation_labels,
            cnn_validation_probabilities,
            validation_frame,
            class_names,
            results_dir,
        ),
    }

    train_embeddings, train_labels = _extract_embeddings(
        model,
        train_evaluation_dataset,
        batch_size,
        num_workers,
        device,
    )
    validation_embeddings, validation_labels = _extract_embeddings(
        model,
        validation_dataset,
        batch_size,
        num_workers,
        device,
    )
    np.savez_compressed(
        artifacts_dir / "ham10000_train_validation_embeddings.npz",
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        train_groups=train_groups,
        validation_embeddings=validation_embeddings,
        validation_labels=validation_labels,
    )

    ensemble_results = train_embedding_ensembles(
        embeddings=train_embeddings,
        labels=train_labels,
        groups=train_groups,
        validation_embeddings=validation_embeddings,
        validation_labels=validation_labels,
        output_dir=artifacts_dir,
        seed=seed,
    )
    validation_probabilities = {"cnn": cnn_validation_probabilities}
    for model_name, predictions in ensemble_results["predictions"].items():
        validation_probabilities[model_name] = predictions["validation"]
        validation_reports[model_name] = _evaluate_model(
            f"{model_name}_validation",
            validation_labels,
            predictions["validation"],
            validation_frame,
            class_names,
            results_dir,
        )

    selected_model = max(
        validation_reports,
        key=lambda name: validation_reports[name]["macro avg"]["f1-score"],
    )
    with (artifacts_dir / "model_selection.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump({
            "selected_model": selected_model,
            "model_artifact": str(
                checkpoint_path
                if selected_model == "cnn"
                else artifacts_dir / (
                    "ham10000_embedding_stacking.joblib"
                    if selected_model == "stacking"
                    else f"ham10000_{selected_model}.joblib"
                )
            ),
            "selection_split": "validation",
            "selection_metric": "macro_f1",
            "validation_macro_f1": validation_reports[selected_model][
                "macro avg"
            ]["f1-score"],
        }, handle, indent=2)

    class_reports = {
        "validation": validation_reports,
        "selected_model": selected_model,
        "selection_split": "validation",
        "selection_metric": "macro_f1",
    }
    if test_frame is not None:
        if selected_model == "cnn":
            test_labels, test_probabilities = _predict(model, test_loader, device)
        else:
            test_embeddings, test_labels = _extract_embeddings(
                model,
                test_dataset,
                batch_size,
                num_workers,
                device,
            )
            np.savez_compressed(
                artifacts_dir / "ham10000_test_embeddings.npz",
                test_embeddings=test_embeddings,
                test_labels=test_labels,
            )
            test_probabilities = predict_embedding_model(
                selected_model,
                ensemble_results["models"],
                ensemble_results["classes"],
                test_embeddings,
            )

        class_reports["selected_model_test"] = _evaluate_model(
            f"{selected_model}_selected_test",
            test_labels,
            test_probabilities,
            test_frame,
            class_names,
            results_dir,
        )
    with (results_dir / "metrics_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(class_reports, handle, indent=2)
    print(f"Metrics saved to {results_dir.resolve()}")
    return checkpoint_path
