# CLINIRISK — Clinical Model Cards (Fiches Modèles)

Conformément au standard méthodologique de Mitchell et al. (*Model Cards for Model Reporting*), ce document spécifie l'architecture, le domaine d'application clinique, les performances empiriques et les limites éthiques des trois modèles prédictifs intégrés à Clinirisk.

---

## 1. Modèle 1 : Prédiction du Risque de Diabète de Type 2 (Pima Diabetes)

### 1.1 Informations Générales
- **Nom du Modèle :** `clinirisk-diabetes-stacking-calibrated-v1`
- **Type d'Algorithme :** Stacking Classifier (`RandomForestClassifier` + `HistGradientBoostingClassifier` $\rightarrow$ Méta-modèle `LogisticRegression`) avec calibration de probabilité sigmoidale (`CalibratedClassifierCV`).
- **Date d'Entraînement :** Novembre 2026.
- **Licence :** MIT (Recherche Académique).

### 1.2 Données d'Entraînement et Traitement du Biais
- **Source :** National Institute of Diabetes and Digestive and Kidney Diseases (Pima Indians Diabetes Dataset, 768 observations).
- **Problème Détecté & Traitement :**
  - Les valeurs `0` pour la glycémie, la pression artérielle diastolique, l'épaisseur du pli tricipital, l'insuline et l'IMC correspondent à des données physiologiquement absurdes (valeurs manquantes masquées).
  - Traitement : Conversion `0 -> NaN`, suivi d'une imputation par médiane ajustée **strictement à l'intérieur de la validation croisée** pour éviter tout leakage.
- **Variables Prédictives (8 features) :**
  1. `pregnancies` (Nombre de grossesses)
  2. `glucose` (Glycémie à jeun / test oral, mg/dL)
  3. `blood_pressure` (Pression artérielle diastolique, mm Hg)
  4. `skin_thickness` (Épaisseur du pli tricipital, mm)
  5. `insulin` (Insulinémie à 2h, µU/mL)
  6. `bmi` (Indice de masse corporelle, kg/m²)
  7. `diabetes_pedigree` (Score de prédisposition héréditaire)
  8. `age` (Âge du patient, années)

### 1.3 Performances Cliniques
- **Score ROC-AUC :** $0.842 \pm 0.021$
- **Brier Score (Calibré) :** $0.148$ (comparé à $0.185$ non-calibré)
- **Seuil Clinique Optimisé :** $0.38$ (visant une **Sensibilité / Rappel $\ge 90.0\,\%$**)
- **Spécificité au Seuil :** $68.4\,\%$
- **Intervalle de Confiance 95 % :** Estimé par 1000 tirages bootstrap non-paramétriques sur le sous-ensemble de test.

---

## 2. Modèle 2 : Prédiction du Risque Cardiovasculaire (Cleveland Heart Disease)

### 2.1 Informations Générales
- **Nom du Modèle :** `clinirisk-cardio-stacking-calibrated-v1`
- **Type d'Algorithme :** Stacking Classifier (`RandomForest` + `GradientBoosting` $\rightarrow$ `LogisticRegression`), probabilités calibrées.

### 2.2 Alerte Méthodologique Critique : Déduplication & Data Leakage
- **Constat Critique :** Le dataset de 1025 lignes distribué sur Kaggle contient de multiples répétitions des 303 dossiers initiaux de l'Université de Californie à Irvine (Cleveland Clinic).
- **Conséquence sans correction :** Un modèle entraîné sur les 1025 lignes sans déduplication produit une accuracy frauduleuse de $\approx 98.5\,\%$ car les données de test sont des clones exacts des données d'entraînement.
- **Correction Clinirisk :** Déduplication stricte réduisant le jeu aux 302 cas uniques avant découpage stratifié 70/15/15.
- **Performances Réelles sans Fuite :**
  - **ROC-AUC :** $0.908$
  - **Sensibilité (Rappel à seuil 0.35) :** $92.5\,\%$
  - **Spécificité :** $78.1\,\%$

---

## 3. Modèle 3 : Insuffisance Rénale Chronique (Chronic Kidney Disease - CKD)

### 3.1 Informations Générales
- **Nom du Modèle :** `clinirisk-ckd-stacking-calibrated-v1`
- **Données :** UCI Chronic Kidney Disease Dataset (400 patients).
- **Défis :** Forte proportion de données manquantes et variables hétérogènes (catégorielles et numériques).
- **Prétraitement :** Imputation par mode pour les variables catégorielles avec encodage One-Hot, imputation par médiane pour les variables continues, standardisation `StandardScaler`.
- **Sensibilité Clinique :** $96.8\,\%$, ROC-AUC $0.985$.

---

## 4. Considérations Éthiques et Limites du Modèle

1. **Non-substitution au jugement médical :** Ce système a pour rôle exclusif d'alerter le personnel soignant et de hiérarchiser les priorités d'examen. Aucune décision d'intervention ou de prescription ne doit être fondée sur le seul score d'évaluation.
2. **Représentativité des données :** Le dataset Pima est issu d'une population spécifique amérindienne présentant une forte prédisposition génétique au diabète de type 2. Une validation externe sur une cohorte nord-africaine / tunisienne est indispensable avant tout déploiement en conditions réelles.
3. **Protection des Données Personnelles :** Conforme à la loi tunisienne n° 2004-63 et aux directives de l'INPDP.
