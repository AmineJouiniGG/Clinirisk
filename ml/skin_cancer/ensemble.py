"""Group-aware embedding classifiers and out-of-fold stacking."""

import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


def _build_estimators(classes, seed: int):
    estimators = [
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        )
    ]

    try:
        from xgboost import XGBClassifier
        estimators.append((
            "xgboost",
            XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                objective="multi:softprob",
                num_class=len(classes),
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=-1,
            ),
        ))
    except ImportError:
        print("XGBoost is unavailable; skipping that embedding model.")

    try:
        from catboost import CatBoostClassifier
        estimators.append((
            "catboost",
            CatBoostClassifier(
                iterations=150,
                depth=6,
                learning_rate=0.05,
                loss_function="MultiClass",
                random_seed=seed,
                verbose=False,
                thread_count=-1,
            ),
        ))
    except ImportError:
        print("CatBoost is unavailable; skipping that embedding model.")
    return estimators


def _aligned_probabilities(estimator, features, classes):
    probabilities = estimator.predict_proba(features)
    aligned = np.zeros((len(features), len(classes)), dtype=np.float64)
    for column, label in enumerate(estimator.classes_):
        aligned[:, np.flatnonzero(classes == label)[0]] = probabilities[:, column]
    return aligned


def _make_oof_features(estimators, embeddings, labels, groups, classes, seed):
    group_counts = [
        len(np.unique(groups[labels == label]))
        for label in classes
    ]
    n_splits = min(5, min(group_counts))
    if n_splits < 2:
        raise ValueError(
            "At least two independent lesion groups per class are needed "
            "for leakage-free stacking."
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    oof_features = np.zeros(
        (len(labels), len(estimators) * len(classes)),
        dtype=np.float64,
    )
    assigned = np.zeros(len(labels), dtype=bool)

    for train_indices, held_out_indices in splitter.split(
        embeddings,
        labels,
        groups,
    ):
        missing_classes = set(classes).difference(labels[train_indices])
        if missing_classes:
            raise ValueError(
                "A stacking fold's training portion is missing classes: "
                f"{sorted(missing_classes)}"
            )
        if assigned[held_out_indices].any():
            raise RuntimeError("A row received more than one out-of-fold prediction.")
        for estimator_index, (_, estimator) in enumerate(estimators):
            fold_model = clone(estimator)
            fold_model.fit(embeddings[train_indices], labels[train_indices])
            probabilities = _aligned_probabilities(
                fold_model,
                embeddings[held_out_indices],
                classes,
            )
            start = estimator_index * len(classes)
            end = start + len(classes)
            oof_features[held_out_indices, start:end] = probabilities
        assigned[held_out_indices] = True

    if not assigned.all():
        raise RuntimeError("Out-of-fold stacking did not predict every training row.")
    return oof_features, n_splits


def _stacking_features(estimators, features, classes):
    return np.concatenate([
        _aligned_probabilities(estimator, features, classes)
        for _, estimator in estimators
    ], axis=1)


def train_embedding_ensembles(
    embeddings: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    validation_embeddings: np.ndarray,
    validation_labels: np.ndarray,
    output_dir: Path,
    seed: int = 42,
) -> dict:
    """Fit base models and a lesion-grouped OOF meta-classifier."""
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("joblib is required to serialize embedding models.") from exc

    labels = np.asarray(labels)
    groups = np.asarray(groups)
    classes = np.unique(labels)
    if not (
        len(embeddings) == len(labels) == len(groups)
        and len(validation_embeddings) == len(validation_labels)
    ):
        raise ValueError("Embedding, label, and group arrays have inconsistent lengths.")

    estimators = _build_estimators(classes, seed)
    if not estimators:
        raise RuntimeError("No embedding classifiers are available.")
    oof_features, n_splits = _make_oof_features(
        estimators,
        embeddings,
        labels,
        groups,
        classes,
        seed,
    )
    meta_classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=seed,
    )
    meta_classifier.fit(oof_features, labels)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = {}
    validation_meta = []
    validation_score = {}
    fitted_estimators = {}

    for name, estimator in estimators:
        estimator.fit(embeddings, labels)
        validation_probabilities = _aligned_probabilities(
            estimator,
            validation_embeddings,
            classes,
        )
        predictions[name] = {
            "validation": validation_probabilities,
        }
        validation_meta.append(validation_probabilities)
        fitted_estimators[name] = estimator
        validation_score[name] = float(
            (validation_probabilities.argmax(axis=1) == validation_labels).mean()
        )
        joblib.dump(estimator, output_dir / f"ham10000_{name}.joblib")

    stacked_validation = np.concatenate(validation_meta, axis=1)
    predictions["stacking"] = {
        "validation": meta_classifier.predict_proba(stacked_validation),
    }
    validation_score["stacking"] = float(
        (
            predictions["stacking"]["validation"].argmax(axis=1)
            == validation_labels
        ).mean()
    )
    fitted_estimators["stacking"] = meta_classifier
    joblib.dump({
        "estimators": fitted_estimators,
        "meta_classifier": meta_classifier,
        "classes": classes,
        "cv_splits": n_splits,
        "grouped_oof": True,
    }, output_dir / "ham10000_embedding_stacking.joblib")

    with (output_dir / "embedding_model_scores.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump({
            "selection_split": "validation",
            "validation_accuracy": validation_score,
            "stacking_cv_splits": n_splits,
            "stacking_cv_grouped": True,
        }, handle, indent=2)
    return {
        "predictions": predictions,
        "models": fitted_estimators,
        "classes": classes,
    }


def predict_embedding_model(
    model_name: str,
    models: dict,
    classes: np.ndarray,
    embeddings: np.ndarray,
) -> np.ndarray:
    if model_name == "stacking":
        base_models = [
            (name, model)
            for name, model in models.items()
            if name != "stacking"
        ]
        meta_features = _stacking_features(base_models, embeddings, classes)
        return models["stacking"].predict_proba(meta_features)

    return _aligned_probabilities(models[model_name], embeddings, classes)
