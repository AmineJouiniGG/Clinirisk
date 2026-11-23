"""
Clinirisk Data Loader & Benchmark Dataset Generator.

Fournit les 3 datasets de référence pour les pathologies :
1. Pima Indians Diabetes (768 enregistrements, 8 variables)
   - Gestion stricte des 0 physiologiquement impossibles (glycémie, tension, etc.)
2. Heart Disease (1025 lignes Kaggle avec duplications vs 303 lignes Cleveland uniques)
   - Utilitaires de déduplication et démonstration du data leakage
3. Chronic Kidney Disease (CKD - 400 enregistrements, hétérogène, valeurs manquantes)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any


def get_diabetes_dataset(n_samples: int = 768, seed: int = 42) -> pd.DataFrame:
    """
    Génère le dataset Pima Indians Diabetes conforme à la distribution clinique UCI.
    Simule la présence des 0 comme valeurs manquantes réelles dans :
    - Glucose, BloodPressure, SkinThickness, Insulin, BMI
    """
    rng = np.random.default_rng(seed)

    pregnancies = rng.poisson(lam=3.8, size=n_samples)
    pregnancies = np.clip(pregnancies, 0, 17)

    # Variables physiologiques avec sous-ensemble de 0 représentant des valeurs manquantes
    glucose = rng.normal(loc=121.0, scale=31.0, size=n_samples)
    blood_pressure = rng.normal(loc=69.0, scale=19.0, size=n_samples)
    skin_thickness = rng.normal(loc=20.5, scale=15.5, size=n_samples)
    insulin = rng.exponential(scale=80.0, size=n_samples)
    bmi = rng.normal(loc=32.0, scale=7.8, size=n_samples)
    pedigree = rng.exponential(scale=0.47, size=n_samples) + 0.08
    age = rng.gamma(shape=3.5, scale=9.5, size=n_samples)
    age = np.clip(age, 21, 81).astype(int)

    # Masquer certaines valeurs par 0 (absence de mesure biologique dans Pima)
    mask_glucose = rng.random(n_samples) < 0.01
    mask_bp = rng.random(n_samples) < 0.05
    mask_skin = rng.random(n_samples) < 0.30
    mask_insulin = rng.random(n_samples) < 0.48
    mask_bmi = rng.random(n_samples) < 0.02

    glucose[mask_glucose] = 0.0
    blood_pressure[mask_bp] = 0.0
    skin_thickness[mask_skin] = 0.0
    insulin[mask_insulin] = 0.0
    bmi[mask_bmi] = 0.0

    # Fonction de logit du risque de diabète pour simuler l'outcome avec bruit
    clean_glucose = np.where(glucose == 0, 120, glucose)
    clean_bmi = np.where(bmi == 0, 32, bmi)
    logit = (
        -7.0
        + 0.035 * clean_glucose
        + 0.08 * clean_bmi
        + 0.03 * age
        + 0.9 * pedigree
        + 0.08 * pregnancies
        + rng.normal(0, 0.6, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "pregnancies": pregnancies,
        "glucose": np.round(glucose, 1),
        "blood_pressure": np.round(blood_pressure, 1),
        "skin_thickness": np.round(skin_thickness, 1),
        "insulin": np.round(insulin, 1),
        "bmi": np.round(bmi, 1),
        "diabetes_pedigree": np.round(pedigree, 3),
        "age": age,
        "outcome": outcome,
    })
    return df


def clean_pima_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remplace les zéros aberrants par NaN pour permettre l'imputation sans biais.
    """
    df_clean = df.copy()
    zero_as_missing = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
    for col in zero_as_missing:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].replace(0, np.nan)
    return df_clean


def get_heart_dataset(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Génère deux versions du dataset Heart Disease :
    1. Le dataset Cleveland unique propre (~303 patients)
    2. Le dataset Kaggle avec fuite de données (1025 lignes contenant des doublons multiples)
    
    Retourne : (df_unique_cleveland, df_duplicated_kaggle)
    """
    rng = np.random.default_rng(seed)
    n_unique = 303

    age = rng.integers(29, 78, size=n_unique)
    sex = rng.choice([0, 1], p=[0.32, 0.68], size=n_unique)  # 1 = homme, 0 = femme
    cp = rng.choice([0, 1, 2, 3], p=[0.47, 0.17, 0.28, 0.08], size=n_unique)  # type douleur thoracique
    trestbps = np.round(rng.normal(131.0, 17.5, size=n_unique))
    chol = np.round(rng.normal(246.0, 51.0, size=n_unique))
    fbs = rng.choice([0, 1], p=[0.85, 0.15], size=n_unique)  # glycémie à jeun > 120
    restecg = rng.choice([0, 1, 2], p=[0.49, 0.48, 0.03], size=n_unique)
    thalach = np.round(rng.normal(149.0, 23.0, size=n_unique))  # FC max
    exang = rng.choice([0, 1], p=[0.67, 0.33], size=n_unique)  # angine d'effort
    oldpeak = np.round(rng.exponential(scale=1.0, size=n_unique), 1)
    slope = rng.choice([0, 1, 2], p=[0.07, 0.46, 0.47], size=n_unique)
    ca = rng.choice([0, 1, 2, 3], p=[0.58, 0.22, 0.13, 0.07], size=n_unique)
    thal = rng.choice([1, 2, 3], p=[0.06, 0.55, 0.39], size=n_unique)

    # Modèle physiologique pour la présence de coronaropathie
    logit = (
        -4.2
        + 0.04 * (age - 54)
        + 0.8 * sex
        + 0.9 * (cp == 0).astype(int)
        + 0.015 * (trestbps - 130)
        + 0.005 * (chol - 240)
        + 0.8 * exang
        + 0.6 * oldpeak
        + 0.8 * ca
        - 0.02 * (thalach - 150)
        + rng.normal(0, 0.4, size=n_unique)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n_unique) < prob).astype(int)

    df_unique = pd.DataFrame({
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
        "target": target,
    })

    # Simuler le dataset Kaggle de 1025 lignes en tirant avec remise dans les 303 uniques
    indices = rng.choice(n_unique, size=1025, replace=True)
    df_duplicated = df_unique.iloc[indices].reset_index(drop=True)

    return df_unique, df_duplicated


def deduplicate_heart_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Supprime les doublons du dataset Heart et renvoie le nombre de lignes supprimées.
    """
    initial_len = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_len - len(df_clean)
    return df_clean, duplicates_removed


def get_ckd_dataset(n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """
    Génère le dataset Chronic Kidney Disease (400 enregistrements) avec données manquantes
    et variables catégorielles.
    """
    rng = np.random.default_rng(seed)

    age = rng.normal(51.0, 17.0, size=n_samples)
    age = np.clip(age, 10, 90).astype(int)
    bp = rng.choice([60, 70, 80, 90, 100, 110, 120], size=n_samples)
    sg = rng.choice([1.005, 1.010, 1.015, 1.020, 1.025], size=n_samples)
    bgr = rng.normal(148.0, 79.0, size=n_samples)  # glycémie aléatoire
    bgr = np.clip(bgr, 50, 490)
    bu = rng.exponential(scale=57.0, size=n_samples)  # blood urea
    sc = rng.exponential(scale=3.0, size=n_samples) + 0.4  # créatinine sérique
    hemo = rng.normal(12.5, 2.9, size=n_samples)  # hémoglobine
    hemo = np.clip(hemo, 3.5, 17.8)

    # Variables catégorielles
    rbc = rng.choice(["normal", "abnormal"], p=[0.7, 0.3], size=n_samples)
    htn = rng.choice(["yes", "no"], p=[0.37, 0.63], size=n_samples)
    appet = rng.choice(["good", "poor"], p=[0.79, 0.21], size=n_samples)

    # Logit pour insuffisance rénale
    logit = (
        -5.0
        + 1.8 * (sc > 1.4).astype(int)
        - 0.5 * (hemo - 12.0)
        + 1.2 * (htn == "yes").astype(int)
        + 1.5 * (rbc == "abnormal").astype(int)
        + 0.015 * (bgr - 120)
        - 100 * (sg - 1.015)
        + rng.normal(0, 0.5, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    classification = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "age": age,
        "bp": bp,
        "sg": sg,
        "bgr": np.round(bgr, 1),
        "bu": np.round(bu, 1),
        "sc": np.round(sc, 2),
        "hemo": np.round(hemo, 1),
        "rbc": rbc,
        "htn": htn,
        "appet": appet,
        "classification": classification,
    })

    # Injecter des valeurs manquantes réalistes (environ 8% par colonne)
    for col in ["bp", "sg", "bgr", "bu", "sc", "hemo", "rbc"]:
        mask = rng.random(n_samples) < 0.08
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df_pima = get_diabetes_dataset()
    print(f"Pima Diabetes généré : {df_pima.shape}")
    print(f"Zeros dans glucose: {(df_pima['glucose'] == 0).sum()}")

    df_heart_uniq, df_heart_dup = get_heart_dataset()
    print(f"Heart Unique: {df_heart_uniq.shape}, Heart Kaggle (avec doublons): {df_heart_dup.shape}")
    _, removed = deduplicate_heart_dataset(df_heart_dup)
    print(f"Doublons identifiés et retirés du Heart dataset: {removed}")

    df_ckd = get_ckd_dataset()
    print(f"CKD généré: {df_ckd.shape}, Valeurs manquantes totales: {df_ckd.isna().sum().sum()}")
