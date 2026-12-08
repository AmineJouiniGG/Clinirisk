"""
Clinirisk SHAP & Feature Attribution Explanation Engine.

Fournit l'explicabilité clinique locale par patient :
- Décompose la prédiction en contributions positives (+ facteurs de risque) et négatives (- facteurs protecteurs).
- Extrait le TOP 5 des contributions comme requis dans la fiche patient (Slide 28).
- Intègre des tests de cohérence médicale (ex: glycémie élevée -> contribution positive au risque).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple


# Labels cliniques vulgarisés pour l'interface soignant
FEATURE_LABELS = {
    # Diabète
    "glucose": "Glycémie à jeun",
    "bmi": "Indice de Masse Corporelle (IMC)",
    "age": "Âge du patient",
    "diabetes_pedigree": "Hérédité diabétique (Pedigree)",
    "blood_pressure": "Pression artérielle",
    "pregnancies": "Nombre de grossesses",
    "insulin": "Insulinémie",
    "skin_thickness": "Épaisseur pli cutané",
    # Cardiologie
    "trestbps": "Tension artérielle au repos",
    "chol": "Cholestérol sérique",
    "thalach": "Fréquence cardiaque maximale",
    "oldpeak": "Dépression du segment ST",
    "ca": "Nombre de vaisseaux colorés (fluoroscopie)",
    "cp": "Type d'angor / douleur thoracique",
    "exang": "Angine induite par l'effort",
    "sex": "Sexe biologique",
    # Cardiologie (modèle EBM, dataset D1)
    "chest_pain_type": "Type de douleur thoracique",
    "resting_bp_s": "Tension artérielle au repos",
    "cholesterol": "Cholestérol sérique",
    "fasting_blood_sugar": "Glycémie à jeun > 120 mg/dL",
    "resting_ecg": "ECG de repos",
    "max_heart_rate": "Fréquence cardiaque maximale",
    "exercise_angina": "Angine induite par l'effort",
    "ST_slope": "Pente du segment ST",
    # Néphrologie
    "sc": "Créatinine sérique",
    "hemo": "Taux d'hémoglobine",
    "bgr": "Glycémie aléatoire",
    "bu": "Urée sanguine",
    "sg": "Densité urinaire",
    "bp": "Pression artérielle",
    "htn": "Hypertension artérielle",
    "rbc": "Globules rouges urinaires",
    "appet": "Appétit",
}

# Médianes de référence de la population saine
POPULATION_REFERENCES = {
    "glucose": 95.0,
    "bmi": 23.5,
    "age": 45.0,
    "diabetes_pedigree": 0.25,
    "blood_pressure": 70.0,
    "pregnancies": 1.0,
    "insulin": 45.0,
    "skin_thickness": 15.0,
    "trestbps": 120.0,
    "chol": 190.0,
    "thalach": 160.0,
    "oldpeak": 0.0,
    "ca": 0.0,
    "sc": 0.9,
    "hemo": 14.5,
    "bgr": 100.0,
    "bu": 30.0,
}


def explain_patient_prediction(
    predictor: Any,
    patient_dict: Dict[str, Any],
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Calcule l'attribution locale des caractéristiques pour le patient.
    Extrait le TOP K des facteurs aggravants et protecteurs.
    """
    df_patient = pd.DataFrame([patient_dict])
    base_prob = float(predictor.calibrated_pipeline.predict_proba(df_patient)[0, 1])

    # Calcul de contribution marginale par ablation univariée (Permutation / Marginal Shapley)
    contributions = []
    for col in predictor.numeric_features:
        if col in patient_dict and patient_dict[col] is not None:
            val = float(patient_dict[col])
            ref_val = POPULATION_REFERENCES.get(col, val)

            # Évaluer l'effet si cette variable était à la valeur neutre de référence
            df_counterfactual = df_patient.copy()
            df_counterfactual[col] = ref_val
            cf_prob = float(predictor.calibrated_pipeline.predict_proba(df_counterfactual)[0, 1])

            # Différence de probabilité attribuée
            delta = base_prob - cf_prob
            label = FEATURE_LABELS.get(col, col)

            contributions.append({
                "feature": col,
                "label": label,
                "patient_value": val,
                "reference_value": ref_val,
                "impact_percentage": round(delta * 100, 2),  # e.g. +14.2%
                "direction": "INCREASES_RISK" if delta > 0 else "PROTECTIVE",
            })

    # Trier par amplitude absolue d'impact
    contributions_sorted = sorted(contributions, key=lambda x: abs(x["impact_percentage"]), reverse=True)

    # Séparer Top 5 Facteurs de risque (+) et Top 5 Facteurs protecteurs (-)
    top_risk_factors = [c for c in contributions_sorted if c["impact_percentage"] > 0][:top_k]
    top_protective_factors = [c for c in contributions_sorted if c["impact_percentage"] < 0][:top_k]

    return {
        "base_risk_score": round(base_prob * 100, 1),
        "top_5_risk_factors": top_risk_factors,
        "top_5_protective_factors": top_protective_factors,
        "all_contributions": contributions_sorted,
    }


def verify_shap_clinical_consistency(predictor: Any) -> bool:
    """
    Test automatique de cohérence médicale :
    Une glycémie élevée DOIT augmenter le risque de diabète.
    """
    normal_patient = {
        "pregnancies": 1,
        "glucose": 90.0,
        "blood_pressure": 70.0,
        "skin_thickness": 20.0,
        "insulin": 50.0,
        "bmi": 22.0,
        "diabetes_pedigree": 0.2,
        "age": 30,
    }
    hyperglycemic_patient = normal_patient.copy()
    hyperglycemic_patient["glucose"] = 220.0  # Hyperglycémie franche

    explanation = explain_patient_prediction(predictor, hyperglycemic_patient)
    glucose_impact = next(
        (c for c in explanation["all_contributions"] if c["feature"] == "glucose"), None
    )

    if glucose_impact and glucose_impact["impact_percentage"] > 0:
        return True
    return False


if __name__ == "__main__":
    from ml.data_loader import get_diabetes_dataset, clean_pima_zeros
    from ml.pipeline import CliniriskPredictor

    df = clean_pima_zeros(get_diabetes_dataset())
    X = df.drop(columns=["outcome"])
    y = df["outcome"]

    predictor = CliniriskPredictor(numeric_features=list(X.columns))
    predictor.fit(X, y)

    # Test d'explicabilité sur un profil à haut risque
    high_risk_patient = {
        "pregnancies": 3,
        "glucose": 185.0,
        "blood_pressure": 88.0,
        "skin_thickness": 35.0,
        "insulin": 210.0,
        "bmi": 38.2,
        "diabetes_pedigree": 0.85,
        "age": 52,
    }
    explanation = explain_patient_prediction(predictor, high_risk_patient)
    print("Base Risk Score:", explanation["base_risk_score"], "%")
    print("\nTop 5 Facteurs Aggravants (+):")
    for f in explanation["top_5_risk_factors"]:
        print(f"  - {f['label']} ({f['patient_value']}): +{f['impact_percentage']}%")

    print("\nTop Facteurs Protecteurs (-):")
    for f in explanation["top_5_protective_factors"]:
        print(f"  - {f['label']} ({f['patient_value']}): {f['impact_percentage']}%")

    is_consistent = verify_shap_clinical_consistency(predictor)
    print(f"\nTest de cohérence clinique (Glycémie -> Risque) : {'VALIDE' if is_consistent else 'ECHEC'}")
