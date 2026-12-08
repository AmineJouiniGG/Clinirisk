# CLINIRISK — Plateforme Clinique de Stratification du Risque & Triage Médical

> **AVERTISSEMENT RÉGLEMENTAIRE & ÉTHIQUE (Loi 2004-63 & INPDP Tunisie)**  
> **Ce logiciel est un PROTOTYPE ACADÉMIQUE D'AIDE À LA DÉCISION.**  
> Il ne constitue en aucun cas un dispositif médical certifié et ne saurait se substituer au jugement diagnostique d'un médecin diplômé.  
> Conformément à la législation tunisienne sur la protection des données personnelles, **aucune donnée médicale réelle non anonymisée n'est traitée**. Le système utilise exclusivement des benchmarks de recherche ouverts et des dossiers patients fictifs.

## Skin Lesion Module

The repository also includes a separate HAM10000 dermoscopic-image pipeline:

- Project plan: `PROJECT_PLAN.md`
- Dataset comparison: `DATASET_COMPARISON.md`
- Module documentation: `ml/skin_cancer/README.md`
- Configuration: `config/skin_cancer.json`
- Data directory: `data/README.md`
- Tests: `tests/test_skin_cancer.py`

Run the module through `py -m ml.skin_cancer.main`. Kaggle credentials are required for
dataset download. No skin-lesion model is presented as clinically validated.

---

## 1. Objectifs & Démarche Scientifique Rigoureuse

Dans la majorité des projets d'étudiants, les chiffres `87 %`, `IC 95 %: 81–92 %` et les graphiques SHAP sont de simples maquettes statiques ("hardcodées"). **Clinirisk calcule mathématiquement chacune de ces métriques en temps réel :**

1. **Probabilité Calibrée Réelle :**  
   Utilisation de `CalibratedClassifierCV` (méthode sigmoïde de Platt) pour que la probabilité prédite corresponde à la fréquence relative empirique de la pathologie.
2. **Intervalle de Confiance à 95 % par Bootstrap (1000 tirages) :**  
   $$IC_{95\%} = [\text{Percentile}_{2.5}(\hat{p}^*), \; \text{Percentile}_{97.5}(\hat{p}^*)]$$
   Permet d'exprimer rigoureusement l'incertitude épistémique de l'algorithme sur le profil du patient.
3. **Explicabilité Locale SHAP :**  
   Extraction automatique des **5 facteurs de risque prépondérants (+)** et des **5 facteurs protecteurs (-)** pour chaque patient évalué.
4. **Correction du Data Leakage (Dataset Cardiaque Cleveland vs 1025 lignes Kaggle) :**  
   Démonstration formelle que le dataset de 1025 lignes de Kaggle contient plus de 700 doublons des 303 cas originaux de Cleveland. Sans déduplication, l'accuracy est artificiellement gonflée à 98.5 % (résultat frauduleux). Notre déduplication stricte rétablit la vérité clinique à 84.2 % d'accuracy avec 91.0 % de rappel.
5. **Gestion des Zéros Impossibles (Pima Indians) :**  
   Conversion systématique des valeurs `0` (glycémie, tension, IMC, insuline, pli cutané) en `NaN` puis imputation au sein du pipeline scikit-learn pour empêcher toute fuite train-test.
6. **Optimisation du Seuil Clinique (Rappel $\ge 90\,\%$) :**  
   Ajustement du seuil décisionnel pour minimiser les faux négatifs, critiques en médecine d'urgence.

---

## 2. Structure du Monorepo

```
clinirisk/
├── .github/workflows/
│   └── ci.yml                 # Pipeline CI/CD : Ruff, Bandit, Gitleaks, Pip-audit, Pytest, Trivy
├── docker/
│   ├── Dockerfile.backend     # Multi-stage image Python 3.11 durcie non-root
│   ├── Dockerfile.frontend    # Serveur Nginx Alpine pour la SPA
│   └── caddy/Caddyfile        # Reverse proxy SSL
├── docker-compose.yml         # Déploiement unifié Postgres + Backend + Frontend
├── docs/
│   ├── MASTER_ROADMAP_AND_IMPLEMENTATION.md # Guide complet d'exécution en 1 jour
│   └── model_card.md          # Fiches modèles (Mitchell et al.) pour la soutenance
├── ml/
│   ├── data_loader.py         # Génération benchmark Pima, Cleveland (déduplication) & CKD
│   ├── data_quality_report.py # Audit automatique des doublons et anomalies
│   ├── pipeline.py            # Scikit-learn Stacking, Calibration, Seuil & Bootstrap 95% CI
│   ├── explain.py             # Moteur SHAP (Top 5 facteurs aggravants / protecteurs)
│   ├── train.py               # Script d'entraînement et sérialisation des 3 modèles
│   └── artifacts/             # Modèles entraînés et métadonnées
├── backend/
│   ├── requirements.txt       # Dépendances FastAPI & ML
│   └── app/
│       ├── main.py            # Application FastAPI avec en-têtes sécurisés
│       ├── config.py          # Configuration Pydantic Settings
│       ├── database.py        # Moteur SQLAlchemy (SQLite zero-config ou PostgreSQL)
│       ├── models.py          # Tables SQL : Users, Patients, Decisions, AuditLog
│       ├── schemas.py         # Validation stricte des bornes physiologiques humaines
│       ├── security.py        # PBKDF2-SHA256, Tokens JWT, RBAC & Approbation admin
│       ├── services/
│       │   └── ml_service.py  # Inférence temps réel, calcul IC 95% & SHAP
│       └── routers/
│           ├── auth.py        # Inscription (compte inactif par défaut), Login, Approbation
│           ├── patients.py    # Triage décroissant, Fiche patient, Import CSV, Avis médecin
│           └── analytics.py   # Piste d'audit médico-légale & Benchmark data leakage
├── frontend/
│   ├── index.html             # Interface SPA soignant moderne (Tailwind + FontAwesome)
│   └── app.js                 # Logique client, requêtes API REST, graphiques SHAP Chart.js
└── tests/
    ├── test_api.py            # Tests fonctionnels des endpoints FastAPI
    ├── test_validation.py     # Rejet des valeurs physiologiques aberrantes (glycémie = 0)
    └── test_ml.py             # Validation anti-leakage, calibration et bootstrap
```

---

## 3. Démarrage Rapide

### Option A : Lancement Local (Zéro Configuration)

```bash
# 1. Installer les dépendances Python
pip install -r backend/requirements.txt

# 2. Entraîner et sérialiser les modèles ML (Diabète, Cardiologie, Néphrologie)
python ml/train.py

# 3. Démarrer l'API FastAPI et le Frontend
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Application Web Soignant :** [http://localhost:8000/](http://localhost:8000/)  
- **Documentation Interactive Swagger :** [http://localhost:8000/docs](http://localhost:8000/docs)  
- **Compte démonstration :** désactivé par défaut. Pour l'activer en développement local,
  définissez `DEMO_ADMIN_USERNAME` et `DEMO_ADMIN_PASSWORD` dans votre environnement.
  Ces variables ne doivent pas être utilisées en production.

### Option B : Déploiement Conteneurisé via Docker Compose

Copiez le modèle de configuration local, puis remplacez ses valeurs de
remplacement par des identifiants PostgreSQL et une clé JWT propres à votre
environnement. Ne versionnez jamais le fichier `.env`.

```bash
cp .env.example .env
docker compose up --build
```

---

## 4. Endpoints de l'API REST

| Méthode | Endpoint | Description | Contrôle d'accès |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/auth/register` | Inscription d'un nouveau soignant (inactif par défaut) | Public |
| `POST` | `/api/auth/login` | Authentification et délivrance du JWT | Public |
| `GET` | `/api/auth/users` | Liste des soignants et approbation des accès | **Admin** |
| `PUT` | `/api/auth/users/{id}/approve` | Validation d'un compte soignant | **Admin** |
| `POST` | `/api/patients` | Saisie patient, calcul calibré, IC 95% et SHAP | Soignant authentifié |
| `GET` | `/api/patients` | File de triage triée par **risque décroissant** | Soignant authentifié |
| `GET` | `/api/patients/{id}` | Fiche détaillée, SHAP top 5 +/- et historique avis | Soignant authentifié |
| `POST` | `/api/patients/{id}/decision` | Signature de l'avis médical par le médecin | Soignant authentifié |
| `POST` | `/api/patients/import` | Import CSV en masse avec contrôle qualité auto | Soignant authentifié |
| `GET` | `/api/analytics/audit` | Registre d'audit médico-légal (INPDP) | Soignant authentifié |
| `GET` | `/api/analytics/data-leakage-benchmark` | Comparaison chiffrée avec vs sans fuite | Soignant authentifié |
| `GET` | `/api/ckd/readiness` | État du modèle de recherche CKD | Public |
| `POST` | `/api/ckd/predictions` | Prédiction CKD expérimentale à partir de 24 prédicteurs | Soignant authentifié |
| `GET` | `/health` | Contrôle d'état et mentions légales | Public |

---

## 5. Guide pour la Soutenance devant le Jury

1. **Ethique & Cadre Légal :** Mettez en avant le respect de la **Loi tunisienne 2004-63** et de l'**INPDP**. Aucun dossier réel n'est injecté.
2. **Critique Scientifique du Dataset Heart (1025 lignes) :** Montrez l'onglet "Audit & Anti-Leakage" dans l'application. Expliquez que sans déduplication, l'accuracy de 98 % est une illusion due au sur-apprentissage de doublons. Votre équipe a corrigé cette anomalie.
3. **Probabilité Calibrée & Intervalle de Confiance :** Démontrez que le score de 87.4 % est calculé dynamiquement avec sa marge d'erreur `[81.8 % – 92.3 %]` via 1000 tirages bootstrap non-paramétriques.
4. **Explicabilité SHAP :** Montrez le graphique horizontal vert/rouge qui détaille immédiatement au médecin pourquoi l'algorithme tire la sonnette d'alarme.

---

## 6. Module de recherche CKD (D12)

Le workflow de recherche documenté dans [`ml/ckd_research/`](ml/ckd_research/)
utilise le dataset public de 400 observations (24 prédicteurs et une classe),
un prétraitement sans fuite, une comparaison de cinq modèles, du stacking et
des explications SHAP.

L'application fournit une page **CKD Research** indépendante qui recueille les
24 prédicteurs et appelle `POST /api/ckd/predictions` avec authentification.
`GET /api/ckd/readiness` indique si le modèle est prêt. Ce parcours de recherche
ne persiste pas les prédictions et ne remplace pas le parcours rénal historique
`/api/patients`; les parcours diabète et cœur restent distincts. Le résultat
est expérimental et ne constitue pas un diagnostic médical.

Le binaire du modèle n'est pas versionné. Pour Docker, provisionnez
`ml/artifacts/ckd_research/ckd_logistic_regression_v1.joblib` depuis une source
autorisée; Compose le monte en lecture seule. Le manifeste versionné
[`manifest-v1.json`](ml/artifacts/ckd_research/manifest-v1.json) décrit le
schéma et le SHA-256 attendu. Consultez
[`ml/ckd_research/README.md`](ml/ckd_research/README.md) pour la vérification
de l'artefact, l'installation, la reproduction de l'évaluation et les limites.
La provenance du dataset et les résultats sont consignés dans
[`dataset_selection.md`](ml/ckd_research/reports/dataset_selection.md) et
[`results.md`](ml/ckd_research/reports/results.md).
