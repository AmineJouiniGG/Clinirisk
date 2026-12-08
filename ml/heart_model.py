"""
heart_model.py - Explainable heart disease risk model (EBM) for a web application.

Model   : Explainable Boosting Machine (interpret), interactions=0, so every
          explanation is one clinical feature.
Data    : D1 "Heart Disease Dataset (Comprehensive)" - cleaned (fake zeros -> missing,
          duplicates removed) -> 918 unique patients, 11 routine clinical features.
Missing : a missing value (None, or 0 for cholesterol / blood pressure / ST slope) gets its own
          "missing" bin during training, and contributes exactly 0 at prediction time.
          Why: in D1, "cholesterol not measured" mostly comes from hospitals with many sick
          patients (88 % sick). Filling it with the median would hide this shortcut inside the
          median value; neutralising it keeps the model honest.

USAGE
-----
1) Train once (offline) and create the model file:
       python heart_model.py train D1_comprehensive.csv
   -> writes ebm_heart_D1.joblib

2) In your application:
       from heart_model import HeartDiseasePredictor
       predictor = HeartDiseasePredictor("ebm_heart_D1.joblib")   # load once at startup
       result = predictor.predict({...patient fields...})          # for each request

3) Quick test from the terminal:
       python heart_model.py predict

4) Optional REST API (needs: pip install fastapi uvicorn):
       uvicorn heart_model:app --port 8000
   -> POST /predict with a JSON body containing the patient fields.

DISCLAIMER: this model supports clinical decisions; it does not replace a doctor.
It has not been validated on external hospital data.

Requirements: pip install interpret-core scikit-learn pandas numpy joblib
"""

from __future__ import annotations

import sys
import json
import warnings
import datetime as dt
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "ebm_heart_D1.joblib"
MODEL_VERSION = "1.0.0"
RANDOM_STATE = 42

# --------------------------------------------------------------------------------------
# Input specification: the 11 features, in the order used by the model.
#   name -> (label shown to users, min, max, allowed codes or None, unit)
# A value of None means "unknown"; the model then uses the training median.
# --------------------------------------------------------------------------------------
FEATURES = {
    "age":                 ("Age",                          18,  100, None,          "years"),
    "sex":                 ("Sex",                          0,   1,   {0: "female", 1: "male"}, ""),
    "chest_pain_type":     ("Chest pain type",              1,   4,   {1: "typical angina", 2: "atypical angina",
                                                                       3: "non-anginal pain", 4: "asymptomatic"}, ""),
    "resting_bp_s":        ("Resting blood pressure",       60,  250, None,          "mm Hg"),
    "cholesterol":         ("Cholesterol",                  80,  700, None,          "mg/dl"),
    "fasting_blood_sugar": ("Fasting blood sugar > 120 mg/dl", 0, 1,  {0: "no", 1: "yes"}, ""),
    "resting_ecg":         ("Resting ECG",                  0,   2,   {0: "normal", 1: "ST-T abnormality",
                                                                       2: "left ventricular hypertrophy"}, ""),
    "max_heart_rate":      ("Maximum heart rate",           50,  230, None,          "bpm"),
    "exercise_angina":     ("Exercise-induced angina",      0,   1,   {0: "no", 1: "yes"}, ""),
    "oldpeak":             ("ST depression (oldpeak)",      -3,  7,   None,          "mm"),
    "ST_slope":            ("ST slope",                     1,   3,   {1: "upsloping", 2: "flat", 3: "downsloping"}, ""),
}
FEATURE_NAMES = list(FEATURES)

# EBM warns that its plots don't show missing values; we handle missing values ourselves
# (contribution = 0), so this warning is not relevant here.
warnings.filterwarnings("ignore", message="Missing values detected")

# Values that mean "not measured" in the original data -> treated as missing.
FAKE_ZERO_COLUMNS = ("cholesterol", "resting_bp_s", "ST_slope")


# ======================================================================================
# 1. TRAINING (run once, offline)
# ======================================================================================
def load_d1(csv_path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read and clean D1 exactly as in the notebook."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    for col in FAKE_ZERO_COLUMNS:                         # fake zeros -> missing
        df.loc[df[col] == 0, col] = np.nan
    df = df.drop_duplicates()                              # each patient once (918)
    return df[FEATURE_NAMES], df["target"].astype(int)


def neutral_contributions(model, X: pd.DataFrame) -> np.ndarray:
    """Exact contribution of each feature, with missing values set to 0 (no effect)."""
    contrib = np.array(model.eval_terms(X), dtype=float)           # (patients, features), log-odds
    missing = X[list(model.term_names_)].isna().to_numpy()         # True where the value is unknown
    contrib[missing] = 0.0                                         # unknown -> neutral
    return contrib


def neutral_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Probability of disease = sigmoid(intercept + sum of contributions), missing = neutral."""
    score = float(model.intercept_[0]) + neutral_contributions(model, X).sum(axis=1)
    return 1.0 / (1.0 + np.exp(-score))


def _new_ebm():
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(interactions=0, random_state=RANDOM_STATE)


def train(csv_path: str, model_path: str = MODEL_PATH, evaluate: bool = True) -> dict:
    """Train the final EBM on 100% of cleaned D1 and save it with its metadata."""
    X, y = load_d1(csv_path)

    metrics = {}
    if evaluate:                                           # honest estimate, same prediction rule as the app
        from sklearn.model_selection import RepeatedStratifiedKFold
        from sklearn.metrics import (accuracy_score, roc_auc_score, average_precision_score,
                                     recall_score, precision_score)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
        scores = {m: [] for m in ("accuracy", "auc", "auprc", "recall", "precision")}
        for tr, te in cv.split(X, y):
            m = _new_ebm().fit(X.iloc[tr], y.iloc[tr])
            p = neutral_proba(m, X.iloc[te]); pred = (p >= 0.5).astype(int); yt = y.iloc[te]
            scores["accuracy"].append(accuracy_score(yt, pred))
            scores["auc"].append(roc_auc_score(yt, p))
            scores["auprc"].append(average_precision_score(yt, p))
            scores["recall"].append(recall_score(yt, pred))
            scores["precision"].append(precision_score(yt, pred))
        metrics = {k: round(float(np.mean(v)), 3) for k, v in scores.items()}
        print("Cross-validation (5 folds x 3 repeats):", metrics)

    model = _new_ebm().fit(X, y)                            # final model: 100% of the data, NaN kept

    bundle = {
        "model": model,
        "features": FEATURE_NAMES,
        "metadata": {
            "version": MODEL_VERSION,
            "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
            "n_patients": int(len(X)),
            "positive_rate": round(float(y.mean()), 3),
            "cv_metrics": metrics,
            "dataset": "D1 Heart Disease Dataset (Comprehensive), cleaned",
        },
    }
    joblib.dump(bundle, model_path)
    print(f"Model trained on {len(X)} patients and saved to {model_path}")
    return bundle["metadata"]


# ======================================================================================
# 2. PREDICTION (used by the application)
# ======================================================================================
class InvalidPatientData(ValueError):
    """Raised when the patient data is missing a field or has an impossible value."""


@dataclass
class Thresholds:
    decision: float = 0.5      # probability >= decision -> "high risk"
    low: float = 0.3           # probability <  low      -> "low risk"; in between -> "moderate"


class HeartDiseasePredictor:
    """Load the model once, then call predict() for each patient."""

    def __init__(self, model_path: str = MODEL_PATH, thresholds: Thresholds | None = None):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.metadata = bundle["metadata"]
        self.thresholds = thresholds or Thresholds()

    # ---------- input checking ----------
    def _validate(self, patient: dict) -> pd.DataFrame:
        unknown = set(patient) - set(self.features)
        if unknown:
            raise InvalidPatientData(f"Unknown field(s): {sorted(unknown)}")

        row = {}
        for name in self.features:
            label, lo, hi, codes, unit = FEATURES[name]
            if name not in patient:
                raise InvalidPatientData(f"Missing field '{name}' ({label}). Use null if unknown.")
            value = patient[name]
            if value is None or value == "":
                row[name] = np.nan                          # unknown -> neutral (no effect)
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise InvalidPatientData(f"'{name}' must be a number, got {patient[name]!r}")
            if name in FAKE_ZERO_COLUMNS and value == 0:
                row[name] = np.nan                          # 0 = not measured
                continue
            if codes is not None and value not in codes:
                raise InvalidPatientData(f"'{name}' must be one of {sorted(codes)} ({codes})")
            if not lo <= value <= hi:
                raise InvalidPatientData(f"'{name}' = {value} is outside the plausible range [{lo}, {hi}] {unit}")
            row[name] = value
        return pd.DataFrame([row], columns=self.features)

    # ---------- text for one feature ----------
    @staticmethod
    def _describe(name: str, value: float) -> str:
        label, _, _, codes, unit = FEATURES[name]
        if np.isnan(value):
            return f"{label}: unknown"
        if codes is not None:
            return f"{label}: {codes[int(value)]}"
        shown = int(value) if float(value).is_integer() else round(value, 1)
        return f"{label}: {shown} {unit}".strip()

    # ---------- main method ----------
    def predict(self, patient: dict, top_n: int = 5) -> dict:
        """
        patient: dict with the 11 fields (None for unknown values).
        Returns the probability, a risk level and the top reasons with their exact contribution.
        """
        raw = self._validate(patient)
        contributions = neutral_contributions(self.model, raw)[0]  # exact contribution of each feature (log-odds)
        proba = float(neutral_proba(self.model, raw)[0])          # = sigmoid(intercept + sum of contributions)

        if proba >= self.thresholds.decision:
            level = "high"
        elif proba >= self.thresholds.low:
            level = "moderate"
        else:
            level = "low"

        order = [i for i in np.argsort(-np.abs(contributions)) if contributions[i] != 0][:top_n]
        reasons = []
        for i in order:
            name = self.model.term_names_[i]
            c = float(contributions[i])
            reasons.append({
                "feature": name,
                "label": FEATURES[name][0],
                "value": None if np.isnan(raw.iloc[0][name]) else float(raw.iloc[0][name]),
                "description": self._describe(name, raw.iloc[0][name]),
                "contribution": round(c, 3),
                "effect": "increases risk" if c > 0 else "decreases risk",
            })

        return {
            "probability": round(proba, 3),
            "risk_level": level,
            "prediction": int(proba >= self.thresholds.decision),
            "reasons": reasons,
            "unknown_fields": [f for f in self.features if np.isnan(raw.iloc[0][f])],   # not used in the score
            "model_version": self.metadata["version"],
            "disclaimer": "Decision-support tool only. It does not replace a medical diagnosis.",
        }

    def global_importance(self) -> list[dict]:
        """Overall importance of each feature (for an 'about the model' page)."""
        imp = self.model.term_importances()
        order = np.argsort(-imp)
        return [{"feature": self.model.term_names_[i], "label": FEATURES[self.model.term_names_[i]][0],
                 "importance": round(float(imp[i]), 3)} for i in order]


# ======================================================================================
# 3. OPTIONAL REST API (FastAPI) - run with: uvicorn heart_model:app --port 8000
# ======================================================================================
try:
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Heart disease risk (EBM)", version=MODEL_VERSION)
    _predictor: HeartDiseasePredictor | None = None

    def _get_predictor() -> HeartDiseasePredictor:
        global _predictor
        if _predictor is None:
            _predictor = HeartDiseasePredictor(MODEL_PATH)       # loaded once
        return _predictor

    @app.post("/predict")
    def predict_endpoint(patient: dict):
        try:
            return _get_predictor().predict(patient)
        except InvalidPatientData as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/model-info")
    def model_info():
        p = _get_predictor()
        return {"metadata": p.metadata, "global_importance": p.global_importance()}

except ImportError:                                               # FastAPI not installed: API disabled
    app = None


# ======================================================================================
# 4. COMMAND LINE
# ======================================================================================
EXAMPLE_PATIENT = {
    "age": 58, "sex": 1, "chest_pain_type": 4, "resting_bp_s": 140, "cholesterol": None,
    "fasting_blood_sugar": 0, "resting_ecg": 0, "max_heart_rate": 110, "exercise_angina": 1,
    "oldpeak": 2.0, "ST_slope": 2,
}

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "train":
        train(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "predict":
        result = HeartDiseasePredictor(MODEL_PATH).predict(EXAMPLE_PATIENT)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(__doc__)
