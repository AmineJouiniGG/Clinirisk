# CLINIRISK — Clinical Model Cards (Fiches Modèles)

Conformément au standard méthodologique de Mitchell et al. (*Model Cards for Model Reporting*), ce document spécifie l'architecture, le domaine d'application clinique, les performances empiriques et les limites éthiques des trois modèles prédictifs intégrés à Clinirisk.

---

## 1. Modèle 1 : Prédiction du Risque de Diabète de Type 2 (dataset D9)

### 1.1 Informations Générales
- **Nom du Modèle :** `doctorain-d9-extratrees`
- **Type d'Algorithme :** Extra Trees, retenu par la procédure de `ml/src/23_amelioration_shap_lime.py` (validation croisée sur le training uniquement, seuil choisi hors-fold). Les scripts `doctorain_reproduction.py` et `23_amelioration_shap_lime.py` ne sont pas modifiés.
- **Données :** `ml/data/D9_clean.csv` (Pima, 768 lignes). Découpage 80/20 stratifié, graine 42.
- **Licence :** MIT (Recherche Académique).

### 1.2 Données d'Entraînement et Traitement du Biais
- **Source :** National Institute of Diabetes and Digestive and Kidney Diseases (Pima Indians Diabetes Dataset, 768 observations).
- **Traitement :** les zéros de glycémie, pression artérielle, pli cutané, insuline et IMC sont des mesures absentes. Ils sont convertis en manquants, puis imputés par la médiane dans le pipeline d'entraînement.
- **Variables (8) :** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, Pedigree, Age.
- **Explication :** SHAP (TreeExplainer) sur le patient. Le modèle cardiaque EBM n'est pas utilisé pour ce score.

### 1.3 Performances sur le test (154 patients, une seule lecture)
- **Accuracy :** 76,62 %
- **ROC-AUC :** 82,17 %
- **Précision :** 71,43 %
- **Rappel :** 55,56 %
- **F1 :** 62,50 %
- **Seuil de décision :** 0,51 (choisi sur le training, accuracy hors-fold)
- **Accuracy de validation croisée (training) :** 77,85 %
- **Intervalle de confiance affiché :** 400 tirages avec un bruit de mesure sur les variables continues du patient.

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
