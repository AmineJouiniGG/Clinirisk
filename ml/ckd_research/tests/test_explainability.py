from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ckd.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    target_to_binary,
)
from ckd.evaluate import positive_probability
from ckd.explainability import _shap_model_components, run_explanations
from ckd.preprocessing import build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_stacking_shap_adapter_returns_ckd_probability():
    random = np.random.default_rng(42)
    features = pd.DataFrame(
        random.normal(size=(60, 2)), columns=["first", "second"]
    )
    target = ((features["first"] + features["second"]) > 0).astype(int)

    def base_pipeline(classifier):
        return Pipeline(
            [
                ("preprocessing", StandardScaler()),
                ("classifier", classifier),
            ]
        )

    stack = StackingClassifier(
        estimators=[
            ("logistic", base_pipeline(LogisticRegression())),
            (
                "forest",
                base_pipeline(RandomForestClassifier(n_estimators=10, random_state=42)),
            ),
        ],
        final_estimator=LogisticRegression(),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        stack_method="predict_proba",
    ).fit(features, target)

    preprocessor, predict_ckd = _shap_model_components(stack)
    adapted = predict_ckd(preprocessor.transform(features))

    assert np.allclose(adapted, positive_probability(stack, features))


def test_full_shap_run_handles_source_row_and_writes_only_to_requested_directory(
    tmp_path,
):
    data = load_dataset(PROJECT_ROOT / "data" / "raw" / "ckd.csv")
    features = data[FEATURE_COLUMNS]
    target = target_to_binary(data[TARGET_COLUMN])
    X_train, X_holdout, y_train, _ = train_test_split(
        features, target, test_size=0.25, stratify=target, random_state=42
    )

    selected_model = Pipeline(
        [
            ("preprocessing", build_preprocessor()),
            ("classifier", DummyClassifier(strategy="prior")),
        ]
    ).fit(X_train, y_train)
    bundle_path = tmp_path / "model_bundle.joblib"
    joblib.dump(
        {"selected_model_name": "Dummy", "selected_model": selected_model},
        bundle_path,
    )

    test_features = X_holdout.sort_index().head(3)
    features_path = tmp_path / "test_features.csv"
    test_features.to_csv(
        features_path, index=True, index_label="source_row", na_rep=""
    )
    background_path = tmp_path / "background_features.csv"
    X_train.sample(n=5, random_state=42).to_csv(
        background_path, index=False, na_rep=""
    )
    output_dir = tmp_path / "shap"

    importance = run_explanations(
        bundle_path=bundle_path,
        features_path=features_path,
        background_path=background_path,
        output_dir=output_dir,
    )

    assert len(importance) == len(FEATURE_COLUMNS)
    assert pd.read_csv(output_dir / "holdout_shap_values.csv").shape == (
        len(test_features),
        len(FEATURE_COLUMNS),
    )
    assert {
        "global_feature_importance.csv",
        "holdout_shap_values.csv",
        "summary_beeswarm.png",
        "summary_bar.png",
        "individual_waterfall.png",
    }.issubset({path.name for path in output_dir.iterdir()})


def test_explainability_refuses_to_replace_existing_outputs(tmp_path):
    bundle_path = tmp_path / "bundle.joblib"
    features_path = tmp_path / "features.csv"
    background_path = tmp_path / "background.csv"
    for path in (bundle_path, features_path, background_path):
        path.write_text("placeholder", encoding="utf-8")
    output_dir = tmp_path / "shap"
    output_dir.mkdir()
    existing = output_dir / "global_feature_importance.csv"
    existing.write_text("preserve this explanation\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_explanations(
            bundle_path=bundle_path,
            features_path=features_path,
            background_path=background_path,
            output_dir=output_dir,
        )

    assert existing.read_text(encoding="utf-8") == "preserve this explanation\n"
