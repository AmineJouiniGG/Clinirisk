"""Training-only model selection and one-time stratified holdout evaluation."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.metrics import make_scorer, recall_score

from ckd.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    default_raw_path,
    load_dataset,
    remove_exact_duplicates,
    target_to_binary,
)
from ckd.evaluate import calculate_metrics, positive_probability, save_evaluation_plots
from ckd.models import RANDOM_STATE, build_models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_SIZE = 0.25
CV_SPLITS = 5
ENVIRONMENT_PACKAGES = (
    "catboost",
    "joblib",
    "matplotlib",
    "numpy",
    "pandas",
    "scikit-learn",
    "seaborn",
    "shap",
    "xgboost",
    "xgboost-cpu",
)


def run_training(
    raw_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    raw_path = Path(raw_path) if raw_path else default_raw_path()
    data, duplicates_removed = remove_exact_duplicates(load_dataset(raw_path))
    X = data[FEATURE_COLUMNS]
    y = target_to_binary(data[TARGET_COLUMN])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    output_root = Path(output_dir) if output_dir else PROJECT_ROOT
    processed_dir = output_root / "data" / "processed"
    reports_dir = output_root / "reports"
    figures_dir = reports_dir / "figures"
    models_dir = output_root / "models"

    output_paths = [
        processed_dir / "test_features.csv",
        processed_dir / "background_features.csv",
        processed_dir / "test_predictions.csv",
        processed_dir / "split_manifest.csv",
        reports_dir / "cv_metrics.csv",
        reports_dir / "cv_fold_metrics.csv",
        reports_dir / "test_metrics.csv",
        reports_dir / "results.md",
        reports_dir / "environment.json",
        models_dir / "model_bundle.joblib",
        models_dir / "final_model.joblib",
    ]
    _ensure_outputs_available(output_paths, figures_dir, overwrite)
    for directory in (processed_dir, reports_dir, figures_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)
    estimators = build_models()

    X_test.sort_index().to_csv(
        processed_dir / "test_features.csv",
        index=True,
        index_label="source_row",
        na_rep="",
    )
    split_labels = pd.Series("train", index=data.index, dtype="string")
    split_labels.loc[X_test.index] = "test"
    pd.DataFrame(
        {
            "source_row": data.index,
            "split": split_labels.loc[data.index].to_numpy(),
            "class": y.loc[data.index].to_numpy(),
        }
    ).to_csv(processed_dir / "split_manifest.csv", index=False)
    background = X_train.sample(
        n=min(30, len(X_train)), random_state=RANDOM_STATE
    )
    background.to_csv(
        processed_dir / "background_features.csv", index=False, na_rep=""
    )

    cv = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall_sensitivity": "recall",
        "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    cv_rows = []
    cv_fold_rows = []
    for name, estimator in estimators.items():
        result = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        cv_fold_rows.extend(
            {
                "model": name,
                "fold": fold,
                "random_state": RANDOM_STATE,
                "cv_splits": CV_SPLITS,
                **{
                    metric: float(result[f"test_{metric}"][fold - 1])
                    for metric in scoring
                },
            }
            for fold in range(1, CV_SPLITS + 1)
        )
        cv_rows.append(
            {
                "model": name,
                **{
                    f"{metric}_mean": float(result[f"test_{metric}"].mean())
                    for metric in scoring
                },
                **{
                    f"{metric}_std": float(result[f"test_{metric}"].std(ddof=1))
                    for metric in scoring
                },
            }
        )
    cv_metrics = pd.DataFrame(cv_rows).sort_values(
        ["roc_auc_mean", "recall_sensitivity_mean"],
        ascending=False,
        ignore_index=True,
    )
    cv_metrics.to_csv(reports_dir / "cv_metrics.csv", index=False)
    pd.DataFrame(cv_fold_rows).to_csv(
        reports_dir / "cv_fold_metrics.csv", index=False
    )
    selected_name = str(cv_metrics.iloc[0]["model"])

    test_predictions = {}
    test_rows = []
    fitted_models = {}
    for name, estimator in estimators.items():
        estimator.fit(X_train, y_train)
        fitted_models[name] = estimator
        probabilities = positive_probability(estimator, X_test)
        predicted = estimator.predict(X_test)
        test_predictions[name] = (predicted, probabilities)
        test_rows.append(
            {"model": name, **calculate_metrics(y_test, predicted, probabilities)}
        )

    test_metrics = pd.DataFrame(test_rows).sort_values(
        "roc_auc", ascending=False, ignore_index=True
    )
    test_metrics.to_csv(reports_dir / "test_metrics.csv", index=False)
    _write_results_report(
        reports_dir / "results.md",
        selected_name,
        cv_metrics,
        test_metrics,
        len(X_train),
        len(X_test),
    )
    save_evaluation_plots(y_test, test_predictions, figures_dir)

    prediction_frame = pd.DataFrame(
        {
            "actual_class": y_test.to_numpy(),
            **{
                f"predicted_{name.lower().replace(' ', '_')}": predicted
                for name, (predicted, _) in test_predictions.items()
            },
            **{
                f"probability_{name.lower().replace(' ', '_')}": probabilities
                for name, (_, probabilities) in test_predictions.items()
            },
        },
        index=X_test.index,
    ).sort_index()
    prediction_frame.index.name = "source_row"
    prediction_frame.to_csv(processed_dir / "test_predictions.csv")

    bundle = {
        "selected_model_name": selected_name,
        "selected_model": fitted_models[selected_name],
        "models": fitted_models,
        "feature_columns": FEATURE_COLUMNS,
        "positive_class": "ckd",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
        "selection_metric": "training-only mean stratified CV ROC-AUC",
        "duplicate_rows_removed": duplicates_removed,
        "environment": _runtime_environment(
            raw_path,
            list(fitted_models),
            X_train,
            X_test,
            duplicates_removed,
        ),
    }
    joblib.dump(bundle, models_dir / "model_bundle.joblib")
    joblib.dump(bundle["selected_model"], models_dir / "final_model.joblib")
    (reports_dir / "environment.json").write_text(
        json.dumps(bundle["environment"], indent=2) + "\n", encoding="utf-8"
    )

    print(f"Training rows: {len(X_train)}; holdout rows: {len(X_test)}")
    print(f"Exact duplicate rows removed before splitting: {duplicates_removed}")
    print(f"Selected from training-only CV by ROC-AUC: {selected_name}")
    print("\nTraining cross-validation metrics:")
    print(cv_metrics.to_string(index=False))
    print("\nFinal holdout metrics:")
    print(test_metrics.to_string(index=False))
    print(f"\nMetrics, plots, and model artifacts saved under {output_root}")
    return test_metrics


def _ensure_outputs_available(
    output_paths: list[Path], figures_dir: Path, overwrite: bool
) -> None:
    if overwrite:
        return
    existing = [path for path in output_paths if path.exists()]
    if figures_dir.is_dir() and any(figures_dir.iterdir()):
        existing.append(figures_dir)
    if existing:
        paths = "\n".join(f"- {path}" for path in existing)
        raise FileExistsError(
            "Training outputs already exist; refusing to overwrite them. "
            "Choose a separate output directory or pass --overwrite:\n"
            f"{paths}"
        )


def _runtime_environment(
    raw_path: Path,
    model_names: list[str],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    duplicates_removed: int,
) -> dict[str, object]:
    packages = {}
    for package in ENVIRONMENT_PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    repository_root = PROJECT_ROOT.parents[1]

    def git_output(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {
        "python_version": platform.python_version(),
        "operating_system": platform.platform(),
        "execution_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {
            "branch": git_output("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git_output("rev-parse", "HEAD"),
            "working_tree_dirty": bool(git_output("status", "--porcelain")),
        },
        "dataset": {
            "path": str(raw_path),
            "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        },
        "split_audit": {
            "exact_duplicate_rows_removed_before_split": duplicates_removed,
            "row_index_overlap_count": len(set(X_train.index) & set(X_test.index)),
            "identical_predictor_rows_across_split": _identical_cross_split_rows(
                X_train, X_test
            ),
        },
        "random_seed": RANDOM_STATE,
        "training_configuration": {
            "test_size": TEST_SIZE,
            "cv_splits": CV_SPLITS,
            "cv_strategy": "StratifiedKFold(shuffle=True)",
            "models": model_names,
            "positive_class": "ckd",
            "selection_metric": "training-only mean stratified CV ROC-AUC",
        },
        "packages": packages,
    }


def _identical_cross_split_rows(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> int:
    def row_key(row: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(None if pd.isna(value) else value for value in row)

    training_rows = {
        row_key(row) for row in X_train.itertuples(index=False, name=None)
    }
    return sum(
        row_key(row) in training_rows
        for row in X_test.itertuples(index=False, name=None)
    )


def _write_results_report(
    path: Path,
    selected_name: str,
    cv_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    training_rows: int,
    holdout_rows: int,
) -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall_sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "Average precision (PR-AUC)"),
    ]
    lines = [
        "# CKD run results",
        "",
        f"- Training rows: {training_rows}; holdout rows: {holdout_rows}.",
        "- Positive class: `ckd` (1); negative class: `notckd` (0).",
        f"- Selected by training-only mean 5-fold CV ROC-AUC: **{selected_name}**.",
        "- The holdout was not used for model selection or tuning.",
        "- `pr_auc` is average precision.",
        "",
        "## Stratified training cross-validation",
        "",
        "| Model | " + " | ".join(label for _, label in metrics) + " |",
        "| --- | " + " | ".join("---:" for _ in metrics) + " |",
    ]
    for _, row in cv_metrics.iterrows():
        values = [
            f"{row[name + '_mean']:.6f} ± {row[name + '_std']:.6f}"
            for name, _ in metrics
        ]
        lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Holdout evaluation",
            "",
            "| Model | "
            + " | ".join(label for _, label in metrics)
            + " | TN | FP | FN | TP |",
            "| --- | "
            + " | ".join("---:" for _ in metrics)
            + " | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in test_metrics.iterrows():
        values = [f"{row[name]:.6f}" for name, _ in metrics]
        counts = [
            str(int(row[name]))
            for name in (
                "true_negative",
                "false_positive",
                "false_negative",
                "true_positive",
            )
        ]
        lines.append(
            f"| {row['model']} | "
            + " | ".join(values + counts)
            + " |"
        )
    lines.extend(
        [
            "",
            "Scores describe this small, single-source dataset only; they do not",
            "establish external validity, clinical utility, or diagnostic safety.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Output root (default: CKD research project directory).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing training outputs in the output directory.",
    )
    args = parser.parse_args(argv)
    run_training(output_dir=args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
