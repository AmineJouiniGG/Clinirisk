from pathlib import Path

import numpy as np

from ckd.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset
from ckd.preprocessing import build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_preprocessor_fits_only_predictor_schema_and_handles_missing_training_values():
    data = load_dataset(PROJECT_ROOT / "data" / "raw" / "ckd.csv")
    training_features = data.iloc[:300][FEATURE_COLUMNS]
    heldout_features = data.iloc[300:][FEATURE_COLUMNS].copy()
    heldout_features.loc[:, "age"] = 100000
    preprocessor = build_preprocessor().fit(training_features)

    numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps[
        "imputer"
    ]
    assert TARGET_COLUMN not in preprocessor.feature_names_in_
    assert preprocessor.feature_names_in_.tolist() == FEATURE_COLUMNS
    assert numeric_imputer.statistics_[0] == training_features["age"].median()
    assert np.isfinite(preprocessor.transform(heldout_features)).all()
