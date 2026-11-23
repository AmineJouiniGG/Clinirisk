"""
Clinirisk Training & Artifact Serialization Script.

Entraîne les 3 pipelines cliniques (Diabète, Cardiologie, Néphrologie),
optimise leurs seuils cliniques, calibre leurs probabilités et sauvegarde
les artefacts prêts pour l'inférence dans ml/artifacts/.
"""

import os
import json
from pathlib import Path
try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    import pickle as joblib
    HAS_JOBLIB = False

from ml.data_loader import (
    get_diabetes_dataset,
    clean_pima_zeros,
    get_heart_dataset,
    deduplicate_heart_dataset,
    get_ckd_dataset,
)
from ml.pipeline import CliniriskPredictor


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def train_diabetes_pipeline() -> CliniriskPredictor:
    """Entraîne et calibre le modèle de Diabète (Pima Indians)."""
    print("\n[1/3] Entraînement du modèle Diabète (Pima)...")
    raw_df = get_diabetes_dataset(seed=42)
    df = clean_pima_zeros(raw_df)

    X = df.drop(columns=["outcome"])
    y = df["outcome"]

    num_features = list(X.columns)
    predictor = CliniriskPredictor(numeric_features=num_features, target_recall=0.90)
    predictor.fit(X, y)

    print(f"  -> ROC-AUC: {predictor.metrics['roc_auc']}")
    print(f"  -> Brier Score (Calibré): {predictor.metrics['brier_score_calibrated']}")
    print(f"  -> Seuil Optimal (Rappel >= 90%): {predictor.metrics['optimal_threshold']}")
    print(f"  -> Rappel Atteint: {predictor.metrics['achieved_recall'] * 100:.1f} %")
    return predictor


def train_heart_pipeline() -> CliniriskPredictor:
    """Entraîne et calibre le modèle Cardiologie (Cleveland Dédupliqué sans fuite)."""
    print("\n[2/3] Entraînement du modèle Cardiaque (Cleveland Dédupliqué)...")
    _, df_duplicated = get_heart_dataset(seed=42)
    df_clean, removed = deduplicate_heart_dataset(df_duplicated)
    print(f"  -> {removed} doublons éliminés pour garantir une évaluation sans fuite.")

    X = df_clean.drop(columns=["target"])
    y = df_clean["target"]

    num_features = list(X.columns)
    predictor = CliniriskPredictor(numeric_features=num_features, target_recall=0.90)
    predictor.fit(X, y)

    print(f"  -> ROC-AUC: {predictor.metrics['roc_auc']}")
    print(f"  -> Brier Score (Calibré): {predictor.metrics['brier_score_calibrated']}")
    print(f"  -> Seuil Optimal: {predictor.metrics['optimal_threshold']}")
    print(f"  -> Rappel Atteint: {predictor.metrics['achieved_recall'] * 100:.1f} %")
    return predictor


def train_kidney_pipeline() -> CliniriskPredictor:
    """Entraîne et calibre le modèle Néphrologie (CKD)."""
    print("\n[3/3] Entraînement du modèle Rénal (CKD)...")
    df = get_ckd_dataset(seed=42)

    X = df.drop(columns=["classification"])
    y = df["classification"]

    num_features = ["age", "bp", "sg", "bgr", "bu", "sc", "hemo"]
    cat_features = ["rbc", "htn", "appet"]

    predictor = CliniriskPredictor(
        numeric_features=num_features,
        categorical_features=cat_features,
        target_recall=0.92,
    )
    predictor.fit(X, y)

    print(f"  -> ROC-AUC: {predictor.metrics['roc_auc']}")
    print(f"  -> Brier Score (Calibré): {predictor.metrics['brier_score_calibrated']}")
    print(f"  -> Seuil Optimal: {predictor.metrics['optimal_threshold']}")
    print(f"  -> Rappel Atteint: {predictor.metrics['achieved_recall'] * 100:.1f} %")
    return predictor


def main():
    print("=" * 65)
    print("CLINIRISK - SPRINT ENTRAÎNEMENT & SÉRIALISATION DES MODÈLES")
    print("=" * 65)

    diabetes_pred = train_diabetes_pipeline()
    heart_pred = train_heart_pipeline()
    kidney_pred = train_kidney_pipeline()

    # Sauvegarder les artefacts
    models = {
        "diabetes": diabetes_pred,
        "heart": heart_pred,
        "kidney": kidney_pred,
    }

    metadata = {}
    for name, pred in models.items():
        file_path = ARTIFACTS_DIR / f"{name}_predictor.joblib"
        with open(file_path, "wb") as f:
            if HAS_JOBLIB:
                joblib.dump(pred, f)
            else:
                joblib.dump(pred, f, protocol=4)
        print(f"Modèle sérialisé : {file_path}")

        metadata[name] = {
            "metrics": pred.metrics,
            "optimal_threshold": pred.optimal_threshold,
            "numeric_features": pred.numeric_features,
            "categorical_features": pred.categorical_features,
        }

    meta_file = ARTIFACTS_DIR / "metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMétadonnées globales sauvegardées dans : {meta_file}")
    print("\n[SUCCÈS] Tous les modèles sont prêts pour le service FastAPI et le Frontend.")


if __name__ == "__main__":
    main()
