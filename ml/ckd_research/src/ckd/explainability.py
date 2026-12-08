"""Model-agnostic SHAP explanations for the selected CKD estimator."""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ckd.evaluate import positive_probability
from ckd.data_loader import (
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    clean_dataset,
)
from ckd.train import PROJECT_ROOT

EXPLANATION_SIZE = 50


def run_explanations(
    bundle_path: str | Path | None = None,
    features_path: str | Path | None = None,
    background_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    bundle_path = Path(bundle_path or PROJECT_ROOT / "models" / "model_bundle.joblib")
    features_path = Path(
        features_path or PROJECT_ROOT / "data" / "processed" / "test_features.csv"
    )
    background_path = Path(
        background_path
        or PROJECT_ROOT / "data" / "processed" / "background_features.csv"
    )
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}; run ckd.train first."
        )
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Holdout features not found at {features_path}; run ckd.train first."
        )
    if not background_path.is_file():
        raise FileNotFoundError(
            f"Training background not found at {background_path}; run ckd.train first."
        )
    output_dir = Path(output_dir or PROJECT_ROOT / "reports" / "shap")
    _ensure_outputs_available(output_dir, overwrite)

    bundle = joblib.load(bundle_path)
    selected_model = bundle["selected_model"]

    def read_features(path: Path) -> pd.DataFrame:
        frame = pd.read_csv(path, dtype="string", keep_default_na=False)
        frame = frame.drop(columns=["source_row"], errors="ignore")
        frame[TARGET_COLUMN] = "ckd"
        return clean_dataset(frame).drop(columns=TARGET_COLUMN)

    features = read_features(features_path)
    background = read_features(background_path)
    if features.empty:
        raise ValueError("No holdout examples are available for explanations.")
    if background.empty:
        raise ValueError("No training examples are available for the SHAP background.")
    explanation_size = min(EXPLANATION_SIZE, len(features))
    explain_indices = np.arange(explanation_size)
    explain_features = features.iloc[explain_indices]
    preprocessor, predict_transformed = _shap_model_components(selected_model)
    transformed_background = preprocessor.transform(background)
    transformed_explanations = preprocessor.transform(explain_features)
    transformed_names = list(preprocessor.get_feature_names_out())

    def predict_ckd_probability(values: np.ndarray) -> np.ndarray:
        return predict_transformed(np.asarray(values, dtype=float))

    explainer = shap.Explainer(
        predict_ckd_probability,
        shap.maskers.Independent(transformed_background),
        algorithm="permutation",
        feature_names=transformed_names,
    )
    explanations = explainer(
        transformed_explanations,
        max_evals=max(2 * features.shape[1] + 1, 200),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    values = np.asarray(explanations.values)
    raw_feature_names = list(features.columns)
    feature_groups = _group_transformed_features(transformed_names, raw_feature_names)
    grouped_values = np.column_stack(
        [
            values[:, indices].sum(axis=1)
            for indices in feature_groups.values()
        ]
    )
    importance = pd.DataFrame(
        {
            "feature": list(feature_groups),
            "mean_absolute_shap": np.abs(grouped_values).mean(axis=0),
            "mean_shap": grouped_values.mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False, ignore_index=True)
    importance.to_csv(output_dir / "global_feature_importance.csv", index=False)

    pd.DataFrame(grouped_values, columns=raw_feature_names).to_csv(
        output_dir / "holdout_shap_values.csv", index=False
    )
    shap.plots.beeswarm(explanations, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output_dir / "summary_beeswarm.png", dpi=160, bbox_inches="tight")
    plt.close()

    shap.plots.bar(explanations, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output_dir / "summary_bar.png", dpi=160, bbox_inches="tight")
    plt.close()

    shap.plots.waterfall(explanations[0], show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(output_dir / "individual_waterfall.png", dpi=160, bbox_inches="tight")
    plt.close()

    print(f"Explained model: {bundle['selected_model_name']}")
    print(f"Training background rows: {len(background)}; "
          f"holdout examples: {explanation_size}")
    print(f"SHAP outputs: {output_dir}")
    print(importance.head(10).to_string(index=False))
    return importance


def _shap_model_components(model):
    if hasattr(model, "named_steps") and "preprocessing" in model.named_steps:
        preprocessor = model.named_steps["preprocessing"]
        classifier = model.named_steps["classifier"]

        def predict_transformed(values: np.ndarray) -> np.ndarray:
            return positive_probability(classifier, values)

        return preprocessor, predict_transformed

    if hasattr(model, "named_estimators_"):
        estimators = list(model.named_estimators_.values())
        if not estimators or "preprocessing" not in estimators[0].named_steps:
            raise ValueError("Stacking model base estimators lack CKD preprocessing.")
        preprocessor = estimators[0].named_steps["preprocessing"]

        def predict_transformed(values: np.ndarray) -> np.ndarray:
            base_probabilities = np.column_stack(
                [
                    positive_probability(
                        estimator.named_steps["classifier"], values
                    )
                    for estimator in estimators
                ]
            )
            return positive_probability(model.final_estimator_, base_probabilities)

        return preprocessor, predict_transformed

    raise TypeError(f"Unsupported selected estimator for SHAP: {type(model).__name__}")


def _group_transformed_features(
    transformed_names: list[str], raw_feature_names: list[str]
) -> dict[str, list[int]]:
    groups = {feature: [] for feature in raw_feature_names}
    for index, name in enumerate(transformed_names):
        source_feature = next(
            (
                feature
                for feature in raw_feature_names
                if name == feature
                or name.startswith(f"{feature}_")
                or name == f"missingindicator_{feature}"
            ),
            None,
        )
        if source_feature is None:
            raise ValueError(f"Cannot map encoded SHAP feature {name!r} to source data.")
        groups[source_feature].append(index)
    empty_groups = [name for name, indices in groups.items() if not indices]
    if empty_groups:
        raise ValueError(f"Missing encoded SHAP features for: {empty_groups}")
    return groups


def _ensure_outputs_available(output_dir: Path, overwrite: bool) -> None:
    expected_outputs = (
        "global_feature_importance.csv",
        "holdout_shap_values.csv",
        "summary_beeswarm.png",
        "summary_bar.png",
        "individual_waterfall.png",
    )
    existing = [output_dir / name for name in expected_outputs if (output_dir / name).exists()]
    if existing and not overwrite:
        paths = "\n".join(f"- {path}" for path in existing)
        raise FileExistsError(
            "SHAP outputs already exist; refusing to overwrite them. "
            "Pass --overwrite after preserving any results you need:\n"
            f"{paths}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-path", type=Path)
    parser.add_argument("--features-path", type=Path)
    parser.add_argument("--background-path", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "shap",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing SHAP outputs.",
    )
    args = parser.parse_args(argv)
    run_explanations(
        bundle_path=args.bundle_path,
        features_path=args.features_path,
        background_path=args.background_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
