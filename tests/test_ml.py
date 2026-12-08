import pytest
import numpy as np
import pandas as pd

from ml.data_loader import (
    get_diabetes_dataset,
    clean_pima_zeros,
    get_heart_dataset,
    deduplicate_heart_dataset,
)
from ml.pipeline import CliniriskPredictor, evaluate_data_leakage_impact
from ml.explain import explain_patient_prediction, verify_shap_clinical_consistency


def test_pima_zero_imputation_preprocessing():
    """Vérifie que les 0s physiologiquement impossibles de Pima sont convertis en NaN."""
    df_raw = get_diabetes_dataset(n_samples=200, seed=42)
    df_clean = clean_pima_zeros(df_raw)

    for col in ["glucose", "blood_pressure", "bmi"]:
        # Il ne doit plus y avoir de zéros
        assert (df_clean[col] == 0).sum() == 0
        # Mais il doit y avoir des NaN issus des zéros masqués
        if (df_raw[col] == 0).sum() > 0:
            assert df_clean[col].isna().sum() > 0


def test_heart_deduplication_and_leakage():
    """
    Vérifie que la fonction de déduplication identifie les doublons
    et confirme l'écart de performance dû au data leakage.
    """
    df_unique, df_duplicated = get_heart_dataset(seed=42)
    assert len(df_duplicated) == 1025
    assert len(df_unique) == 303

    df_clean, removed = deduplicate_heart_dataset(df_duplicated)
    assert removed > 600
    assert len(df_clean) <= 303

    # Étude de fuite de données
    leakage_study = evaluate_data_leakage_impact(seed=42)
    acc_leaked = leakage_study["with_leakage_1025_rows"]["accuracy"]
    acc_clean = leakage_study["without_leakage_303_rows"]["accuracy"]
    # Le modèle avec fuite a une accuracy artificiellement gonflée
    assert acc_leaked > acc_clean
    assert leakage_study["delta_accuracy_drop"] > 5.0


def test_bootstrap_confidence_interval_bounds():
    """Vérifie que l'intervalle de confiance 95 % est valide et encadre le score."""
    raw_df = clean_pima_zeros(get_diabetes_dataset(n_samples=300, seed=42))
    X = raw_df.drop(columns=["outcome"])
    y = raw_df["outcome"]

    predictor = CliniriskPredictor(numeric_features=list(X.columns), target_recall=0.90)
    predictor.fit(X, y)

    patient = {
        "pregnancies": 2,
        "glucose": 150.0,
        "blood_pressure": 80.0,
        "skin_thickness": 25.0,
        "insulin": 120.0,
        "bmi": 32.0,
        "diabetes_pedigree": 0.5,
        "age": 45,
    }

    res = predictor.predict_risk(patient)
    score = res["risk_score"]
    ci_lower = res["confidence_interval_95"]["lower"]
    ci_upper = res["confidence_interval_95"]["upper"]

    assert 0.0 <= ci_lower <= score
    assert score <= ci_upper <= 100.0
    assert ci_lower < ci_upper


def test_shap_clinical_consistency():
    """Vérifie qu'une glycémie élevée augmente mathématiquement la contribution au risque."""
    raw_df = clean_pima_zeros(get_diabetes_dataset(n_samples=300, seed=42))
    X = raw_df.drop(columns=["outcome"])
    y = raw_df["outcome"]

    predictor = CliniriskPredictor(numeric_features=list(X.columns))
    predictor.fit(X, y)

    is_consistent = verify_shap_clinical_consistency(predictor)
    assert is_consistent is True
