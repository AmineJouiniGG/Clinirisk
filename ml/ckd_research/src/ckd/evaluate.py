"""Holdout evaluation and diagnostic visualizations."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def positive_probability(model, features: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return P(CKD) using the estimator's explicit class order."""
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Fitted estimator does not contain the positive CKD class.")
    return model.predict_proba(features)[:, classes.index(1)]


def calculate_metrics(
    truth: pd.Series | np.ndarray, predicted: np.ndarray, probabilities: np.ndarray
) -> dict[str, float]:
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    specificity = (
        float(true_negative / (true_negative + false_positive))
        if true_negative + false_positive
        else float("nan")
    )
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall_sensitivity": float(
            recall_score(truth, predicted, zero_division=0)
        ),
        "specificity": specificity,
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "pr_auc": float(average_precision_score(truth, probabilities)),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }


def save_evaluation_plots(
    y_test: pd.Series,
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: str | Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    display_labels = ["notckd (0)", "ckd (1)"]

    for name, (predicted, _) in predictions.items():
        matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
        display = ConfusionMatrixDisplay(matrix, display_labels=display_labels)
        display.plot(cmap="Blues", colorbar=False)
        plt.title(f"{name} — holdout confusion matrix")
        plt.tight_layout()
        plt.savefig(output / f"confusion_matrix_{_slug(name)}.png", dpi=160)
        plt.close()

    fig, axis = plt.subplots(figsize=(7, 6))
    for name, (_, probabilities) in predictions.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test, probabilities
        )
        auc = roc_auc_score(y_test, probabilities)
        axis.plot(false_positive_rate, true_positive_rate, label=f"{name} (AUC {auc:.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC curves")
    axis.legend(loc="lower right", fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "roc_curves.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    for name, (_, probabilities) in predictions.items():
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        average_precision = average_precision_score(y_test, probabilities)
        axis.plot(recall, precision, label=f"{name} (AP {average_precision:.3f})")
    axis.set(
        xlabel="Recall / sensitivity",
        ylabel="Precision",
        title="Precision–recall curves",
    )
    axis.legend(loc="best", fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "precision_recall_curves.png", dpi=160)
    plt.close(fig)


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in value)
