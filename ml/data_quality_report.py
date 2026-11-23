"""
Clinirisk Automated Data Quality Report (Contrôle Qualité des Données).

Vérifie automatiquement :
1. Zéros anormaux (ex: glycémie = 0, tension = 0)
2. Doublons susceptibles d'introduire du Data Leakage
3. Taux de valeurs manquantes par colonne
4. Aberrations physiologiques hors limites
"""

import json
from datetime import datetime, timezone
from typing import Dict, Any, List
import numpy as np
import pandas as pd


PHYSIOLOGICAL_LIMITS = {
    "glucose": (40.0, 600.0),
    "blood_pressure": (40.0, 260.0),
    "bmi": (10.0, 70.0),
    "age": (1.0, 120.0),
    "trestbps": (60.0, 260.0),
    "chol": (80.0, 600.0),
    "thalach": (40.0, 240.0),
    "sc": (0.1, 25.0),
    "hemo": (3.0, 25.0),
}


def audit_dataframe(df: pd.DataFrame, dataset_name: str = "Dataset") -> Dict[str, Any]:
    """
    Exécute un audit qualité complet sur un DataFrame et renvoie un dictionnaire structuré.
    """
    n_rows, n_cols = df.shape
    duplicate_count = int(df.duplicated().sum())
    duplicate_ratio = round(duplicate_count / max(n_rows, 1), 4)

    # Valeurs manquantes
    missing_by_col = {}
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            missing_by_col[col] = {
                "count": n_missing,
                "percentage": round((n_missing / n_rows) * 100, 2),
            }

    # Zéros suspects (dans des colonnes où 0 est impossible)
    suspicious_zero_cols = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "chol", "trestbps"]
    zeros_detected = {}
    for col in suspicious_zero_cols:
        if col in df.columns:
            n_zeros = int((df[col] == 0).sum())
            if n_zeros > 0:
                zeros_detected[col] = {
                    "count": n_zeros,
                    "percentage": round((n_zeros / n_rows) * 100, 2),
                    "warning": "Zéro impossible physiologiquement - doit être imputé.",
                }

    # Valeurs aberrantes hors bornes physiologiques
    outliers = {}
    for col, (min_val, max_val) in PHYSIOLOGICAL_LIMITS.items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            # Ignorer les zéros déjà signalés
            series_non_zero = series[series > 0]
            abnormal = ((series_non_zero < min_val) | (series_non_zero > max_val)).sum()
            if abnormal > 0:
                outliers[col] = {
                    "count": int(abnormal),
                    "valid_range": f"[{min_val}, {max_val}]",
                }

    # Calcul du score global de qualité (0 à 100)
    penalty = 0
    if duplicate_ratio > 0.05:
        penalty += 30  # Risque sévère de data leakage
    if len(zeros_detected) > 0:
        penalty += 20
    if len(outliers) > 0:
        penalty += 15
    total_missing_ratio = df.isna().sum().sum() / (n_rows * n_cols)
    penalty += int(total_missing_ratio * 40)

    quality_score = max(0, 100 - penalty)
    status = "EXCELLENT" if quality_score >= 85 else ("ACCEPTABLE" if quality_score >= 65 else "CRITIQUE")

    report = {
        "dataset_name": dataset_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_rows": n_rows,
        "total_columns": n_cols,
        "duplicate_rows": duplicate_count,
        "duplicate_percentage": round(duplicate_ratio * 100, 2),
        "data_leakage_risk": "ELEVE" if duplicate_ratio > 0.05 else "FAIBLE",
        "missing_values": missing_by_col,
        "suspicious_zeros": zeros_detected,
        "physiological_outliers": outliers,
        "quality_score": quality_score,
        "quality_status": status,
        "recommendations": [],
    }

    if duplicate_count > 0:
        report["recommendations"].append(
            f"Supprimer {duplicate_count} doublons pour éviter une fuite d'information (data leakage) entre train et test."
        )
    if zeros_detected:
        report["recommendations"].append(
            f"Remplacer les zéros dans {list(zeros_detected.keys())} par NaN avant imputation scikit-learn."
        )
    if not report["recommendations"]:
        report["recommendations"].append("Données saines et prêtes pour l'entraînement clinique.")

    return report


def generate_markdown_report(report: Dict[str, Any]) -> str:
    """Formate le rapport qualité en Markdown pour affichage ou documentation."""
    lines = [
        f"# Rapport de Contrôle Qualité : {report['dataset_name']}",
        f"**Date :** {report['timestamp']} | **Score Qualité :** {report['quality_score']}/100 ({report['quality_status']})",
        "",
        "### 1. Dimensionnement & Risque de Data Leakage",
        f"- **Lignes totales :** {report['total_rows']}",
        f"- **Colonnes :** {report['total_columns']}",
        f"- **Doublons détectés :** {report['duplicate_rows']} ({report['duplicate_percentage']} %)",
        f"- **Risque de fuite d'apprentissage (Leakage) :** `{report['data_leakage_risk']}`",
        "",
        "### 2. Valeurs Aberrantes et Zéros Impossibles",
    ]

    if report["suspicious_zeros"]:
        lines.append("| Variable | Zéros Détectés | % Total | Statut |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for col, data in report["suspicious_zeros"].items():
            lines.append(f"| `{col}` | {data['count']} | {data['percentage']} % | Non physiologique (À imputer) |")
    else:
        lines.append("Aucun zéro physiologiquement anormal détecté.")

    lines.append("")
    lines.append("### 3. Recommandations Pré-Entraînement")
    for r in report["recommendations"]:
        lines.append(f"- {r}")

    return "\n".join(lines)


if __name__ == "__main__":
    from ml.data_loader import get_diabetes_dataset, get_heart_dataset

    df_pima = get_diabetes_dataset()
    rep_pima = audit_dataframe(df_pima, "Pima Indians Diabetes")
    print(generate_markdown_report(rep_pima))

    _, df_heart_dup = get_heart_dataset()
    rep_heart = audit_dataframe(df_heart_dup, "Heart Disease Kaggle (Duplicated)")
    print("\n" + "=" * 50 + "\n")
    print(generate_markdown_report(rep_heart))
