"""HAM10000 classification evaluation utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    pd.DataFrame(report).transpose().to_csv(
        output_dir / "classification_report.csv"
    )
    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    ).to_csv(output_dir / "confusion_matrix.csv")

    return {
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }
