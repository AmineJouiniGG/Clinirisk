"""Tests du modèle cardiaque EBM (ml/heart_model.py + ml/artifacts/ebm_heart_D1.joblib)."""
import pytest
from pydantic import ValidationError

from backend.app.schemas import HeartInput
from backend.app.services.ml_service import MLInferenceEngine
from ml.heart_model import HeartDiseasePredictor

PATIENT = {
    "age": 58, "sex": 1, "chest_pain_type": 4, "resting_bp_s": 140, "cholesterol": None,
    "fasting_blood_sugar": 0, "resting_ecg": 0, "max_heart_rate": 110, "exercise_angina": 1,
    "oldpeak": 2.0, "ST_slope": 2,
}


@pytest.fixture(scope="module")
def engine():
    e = MLInferenceEngine()
    e.load_artifacts()
    return e


def test_heart_uses_ebm(engine):
    assert isinstance(engine.models.get("heart"), HeartDiseasePredictor)


def test_heart_prediction_matches_ebm(engine):
    res = engine.predict("heart", PATIENT)
    expected = engine.models["heart"].predict(PATIENT)["probability"]
    assert abs(res["risk_score"] / 100 - expected) < 1e-3
    assert res["ci_lower"] <= res["risk_score"] <= res["ci_upper"]
    assert res["risk_category"] == "ELEVE"
    assert "cholesterol" in res["shap_summary"]["unknown_fields"]
    top = res["shap_summary"]["top_5_risk_factors"][0]
    assert top["feature"] == "ST_slope" and top["patient_value"] == "plate"


def test_heart_low_risk_profile(engine):
    low = dict(PATIENT, age=35, sex=0, chest_pain_type=2, max_heart_rate=180,
               exercise_angina=0, oldpeak=0.0, ST_slope=1, cholesterol=190)
    assert engine.predict("heart", low)["risk_category"] == "FAIBLE"


def test_heart_schema_empty_and_zero_are_unknown():
    v = HeartInput(chest_pain_type=4, max_heart_rate=120, cholesterol=0, resting_bp_s="", ST_slope="")
    assert v.cholesterol is None and v.resting_bp_s is None and v.ST_slope is None


def test_heart_schema_rejects_bad_code():
    with pytest.raises(ValidationError):
        HeartInput(chest_pain_type=0, max_heart_rate=120)
