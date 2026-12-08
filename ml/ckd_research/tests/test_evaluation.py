import numpy as np

from ckd.evaluate import calculate_metrics


def test_metrics_use_ckd_as_positive_class_and_report_confusion_counts():
    metrics = calculate_metrics(
        truth=np.array([0, 0, 1, 1]),
        predicted=np.array([0, 1, 0, 1]),
        probabilities=np.array([0.1, 0.7, 0.4, 0.9]),
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall_sensitivity"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["roc_auc"] == 0.75
    assert np.isclose(metrics["pr_auc"], 5 / 6)
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1
