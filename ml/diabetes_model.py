"""
Inférence du modèle de détection du diabète (dataset D9).

Les fichiers d'entraînement ne sont pas réécrits :
  ml/src/doctorain_reproduction.py
  ml/src/23_amelioration_shap_lime.py
  ml/data/D9_clean.csv

Ce module appelle ces fonctions pour le jeu D9, garde le pipeline retenu
et l'expose au service Clinirisk. Le modèle cardiaque n'est pas concerné.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier

from ml.explain import FEATURE_LABELS


ML_DIR = Path(__file__).resolve().parent
SRC_DIR = ML_DIR / "src"
ARTIFACT_PATH = ML_DIR / "artifacts" / "diabetes_d9.joblib"
METADATA_PATH = ML_DIR / "artifacts" / "metadata.json"

FIELD_MAP = {
    "pregnancies": "Pregnancies",
    "glucose": "Glucose",
    "blood_pressure": "BloodPressure",
    "skin_thickness": "SkinThickness",
    "insulin": "Insulin",
    "bmi": "BMI",
    "diabetes_pedigree": "Pedigree",
    "age": "Age",
}
D9_TO_APP = {d9: app for app, d9 in FIELD_MAP.items()}

# Bruit de mesure relatif pour l'intervalle de confiance (variables continues).
MEASUREMENT_NOISE = {
    "Glucose": 0.02,
    "BloodPressure": 0.02,
    "SkinThickness": 0.03,
    "Insulin": 0.03,
    "BMI": 0.02,
    "Pedigree": 0.02,
    "Age": 0.01,
}


_SOURCES: Optional[Tuple[Any, Any]] = None


def _import_sources():
    """Charge les deux scripts tels quels (le second ne peut pas s'importer par son nom)."""
    global _SOURCES
    if _SOURCES is not None:
        return _SOURCES
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    import doctorain_reproduction as reproduction

    script = SRC_DIR / "23_amelioration_shap_lime.py"
    spec = importlib.util.spec_from_file_location("amelioration_shap_lime", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger {script}")
    improvement = importlib.util.module_from_spec(spec)
    sys.modules["amelioration_shap_lime"] = improvement
    spec.loader.exec_module(improvement)
    _SOURCES = (reproduction, improvement)
    return _SOURCES


def _prepare_unpickle() -> None:
    """Les estimateurs sérialisés retrouvent leurs classes seulement si les libs sont importées."""
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    import doctorain_reproduction  # noqa: F401
    for _mod in ("catboost", "lightgbm", "xgboost"):
        try:
            __import__(_mod)
        except ImportError:
            pass
    # Compatibilité sklearn >= 1.8 lors du chargement d'artefacts 1.6.x
    import sklearn.compose._column_transformer as _ct
    if not hasattr(_ct, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass
        _ct._RemainderColsList = _RemainderColsList


def fit_d9_bundle() -> Dict[str, Any]:
    """Reprend la sélection de run_dataset('D9') et conserve le pipeline ajusté."""
    warnings.filterwarnings("ignore")
    reproduction, improvement = _import_sources()
    x_all, y, groups, numeric, categorical, _audit = reproduction.load_data("D9", "missing")
    train_idx, test_idx, cv = reproduction.get_split(x_all, y, groups, "paper_like")

    scored: List[Tuple[str, float]] = []
    for name, model in improvement.candidates().items():
        score = improvement.cv_accuracy(
            model, x_all.iloc[train_idx], y[train_idx], numeric, categorical, cv
        )
        scored.append((name, score))
        print(f"  CV {name:22s} {score * 100:6.2f}%", flush=True)
    scored.sort(key=lambda item: (-item[1], item[0]))

    guide_name = scored[0][0]
    guide = improvement.candidates()[guide_name]
    guide_pipe = improvement.make_pipe(guide, numeric, categorical)
    guide_pipe.fit(x_all.iloc[train_idx], y[train_idx])
    try:
        ranking, method = improvement.shap_ranking(
            guide_pipe, x_all.iloc[train_idx], y[train_idx]
        )
    except Exception as exc:
        print(f"  SHAP indisponible ({exc}); repli sur la permutation.", flush=True)
        ranking = improvement.permutation_ranking(
            guide_pipe, x_all.iloc[train_idx], y[train_idx]
        )
        method = "permutation_importance"

    kept, kept_score = improvement.choose_columns(
        ranking, guide, x_all.iloc[train_idx], y[train_idx], numeric, categorical, cv
    )
    work = x_all[kept].copy()
    num, cat = improvement.column_types(kept, numeric)
    _work, num, _score, created = improvement.maybe_interactions(
        ranking, guide, work.iloc[train_idx], y[train_idx], num, cat, cv, kept_score
    )
    if created:
        full = x_all[kept].copy()
        for name in created:
            left, right = name.split("_x_", 1)
            full[name] = pd.to_numeric(full[left], errors="coerce") * pd.to_numeric(
                full[right], errors="coerce"
            )
        work_all = full
    else:
        work_all = x_all[kept].copy()
    num, cat = improvement.column_types(list(work_all.columns), num)

    catalog = improvement.candidates()
    same_features = (not created) and set(map(str, work_all.columns)) == set(map(str, x_all.columns))
    if same_features:
        final_scores = list(scored)
    else:
        final_scores = []
        for name, _old in scored:
            score = improvement.cv_accuracy(
                catalog[name], work_all.iloc[train_idx], y[train_idx], num, cat, cv
            )
            final_scores.append((name, score))
            print(f"  CV final {name:22s} {score * 100:6.2f}%", flush=True)
    final_scores.sort(key=lambda item: (-item[1], item[0]))

    top3 = final_scores[:3]
    vote = VotingClassifier(
        estimators=[(name, catalog[name]) for name, _score in top3],
        voting="soft",
        n_jobs=1,
    )
    vote_score = improvement.cv_accuracy(
        vote, work_all.iloc[train_idx], y[train_idx], num, cat, cv
    )
    winner_name, winner_score = final_scores[0]
    winner = catalog[winner_name]
    if vote_score > winner_score + 1e-4:
        winner_name = "Vote(" + "+".join(name for name, _s in top3) + ")"
        winner = vote
        winner_score = vote_score

    chosen = improvement.make_pipe(winner, num, cat)
    threshold, _oof_acc = improvement.best_threshold(
        chosen, work_all.iloc[train_idx], y[train_idx], cv
    )
    chosen.fit(work_all.iloc[train_idx], y[train_idx])

    proba = chosen.predict_proba(work_all.iloc[test_idx])[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = reproduction.measure(y[test_idx], pred, proba)
    print(
        f"  TEST {winner_name} seuil={threshold:.2f} accuracy={metrics['Accuracy']:.2f}%",
        flush=True,
    )

    train_view = x_all.iloc[train_idx]
    medians: Dict[str, float] = {}
    for col in x_all.columns:
        values = pd.to_numeric(train_view[col], errors="coerce")
        medians[col] = float(values.median()) if values.notna().any() else 0.0

    return {
        "pipeline": chosen,
        "threshold": float(threshold),
        "columns": list(map(str, work_all.columns)),
        "numeric": list(num),
        "categorical": list(cat),
        "interactions": list(created),
        "model_name": winner_name,
        "explanation_method": method,
        "guide_model": guide_name,
        "medians": medians,
        "zero_as_missing": list(reproduction.D9_ZERO_COLS),
        "metrics": {key: (None if isinstance(val, float) and np.isnan(val) else val) for key, val in metrics.items()},
        "cv_accuracy": round(float(winner_score) * 100, 4),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
    }


def _write_metadata(bundle: Dict[str, Any]) -> None:
    current: Dict[str, Any] = {}
    if METADATA_PATH.exists():
        current = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    current["diabetes"] = {
        "model_name": bundle["model_name"],
        "guide_model": bundle["guide_model"],
        "explanation_method": bundle["explanation_method"],
        "dataset": "D9_clean.csv",
        "source_scripts": [
            "ml/src/doctorain_reproduction.py",
            "ml/src/23_amelioration_shap_lime.py",
        ],
        "threshold": bundle["threshold"],
        "cv_accuracy": bundle["cv_accuracy"],
        "metrics": bundle["metrics"],
        "numeric_features": bundle["numeric"],
        "categorical_features": bundle["categorical"],
        "interactions": bundle["interactions"],
        "n_train": bundle["n_train"],
        "n_test": bundle["n_test"],
    }
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")


def save_bundle(bundle: Dict[str, Any]) -> Path:
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _prepare_unpickle()
    joblib.dump(bundle, ARTIFACT_PATH)
    _write_metadata(bundle)
    print(f"Modèle diabète enregistré : {ARTIFACT_PATH}", flush=True)
    return ARTIFACT_PATH


class DiabetesDetector:
    """Pipeline D9 déjà sélectionné, prêt pour un patient."""

    def __init__(self, bundle: Dict[str, Any]):
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.columns: List[str] = list(bundle["columns"])
        self.interactions: List[str] = list(bundle.get("interactions") or [])
        self.model_name = str(bundle["model_name"])
        self.medians: Dict[str, float] = dict(bundle.get("medians") or {})
        self.zero_as_missing = list(bundle.get("zero_as_missing") or [])
        self.metrics = dict(bundle.get("metrics") or {})

    def design_matrix(self, clinical_data: Dict[str, Any], copies: int = 1) -> pd.DataFrame:
        raw: Dict[str, Any] = {}
        for app_name, d9_name in FIELD_MAP.items():
            if app_name in clinical_data and clinical_data[app_name] is not None:
                raw[d9_name] = clinical_data[app_name]
            elif d9_name in clinical_data and clinical_data[d9_name] is not None:
                raw[d9_name] = clinical_data[d9_name]
        frame = pd.DataFrame([raw] * copies)
        for col in self.zero_as_missing:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce").replace(0, np.nan)
        self._fill_interactions(frame)
        for col in self.columns:
            if col not in frame.columns:
                frame[col] = np.nan
        return frame.loc[:, self.columns]

    def _fill_interactions(self, frame: pd.DataFrame) -> None:
        for name in self.interactions:
            left, right = name.split("_x_", 1)
            if left in frame.columns and right in frame.columns:
                frame[name] = pd.to_numeric(frame[left], errors="coerce") * pd.to_numeric(
                    frame[right], errors="coerce"
                )

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(frame)[:, 1], dtype=float)

    def assess(self, clinical_data: Dict[str, Any]) -> Dict[str, Any]:
        frame = self.design_matrix(clinical_data)
        probability = float(self.predict_proba(frame)[0])
        ci_lower, ci_upper = self._confidence_interval(clinical_data, probability)
        contributions = self._contributions(clinical_data, frame, probability)
        risk_pct = round(probability * 100, 1)
        category = "ELEVE" if probability >= 0.70 else ("MODERE" if probability >= 0.30 else "FAIBLE")
        recommendation = (
            "Avis médical prioritaire" if probability >= self.threshold else "Surveillance de routine"
        )
        return {
            "risk_score": risk_pct,
            "ci_lower": round(ci_lower * 100, 1),
            "ci_upper": round(ci_upper * 100, 1),
            "confidence_interval_display": (
                f"[{round(ci_lower * 100, 1)} % – {round(ci_upper * 100, 1)} %]"
            ),
            "risk_category": category,
            "clinical_recommendation": recommendation,
            "shap_summary": {
                "base_risk_score": risk_pct,
                "model": (
                    f"Modèle : {self.model_name} — DoctorAin D9 (Pima), "
                    f"seuil {self.threshold:.2f}"
                ),
                "threshold": self.threshold,
                "top_5_risk_factors": [c for c in contributions if c["impact_percentage"] > 0][:5],
                "top_5_protective_factors": [c for c in contributions if c["impact_percentage"] < 0][:5],
                "all_contributions": contributions,
            },
        }

    def _confidence_interval(self, clinical_data: Dict[str, Any], probability: float) -> Tuple[float, float]:
        draws = 400
        rng = np.random.default_rng(42)
        frame = self.design_matrix(clinical_data, copies=draws)
        for column, scale in MEASUREMENT_NOISE.items():
            if column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            noise = rng.normal(0, scale, size=draws)
            jitter = np.where(np.isnan(values), values, values * (1 + noise))
            frame[column] = jitter
        for column in self.zero_as_missing:
            if column in frame.columns:
                values = pd.to_numeric(frame[column], errors="coerce")
                frame[column] = values.mask(values <= 0)
        self._fill_interactions(frame)
        probs = self.predict_proba(frame.loc[:, self.columns])
        lower = min(float(np.percentile(probs, 2.5)), probability)
        upper = max(float(np.percentile(probs, 97.5)), probability)
        return lower, upper

    def _contributions(
        self, clinical_data: Dict[str, Any], frame: pd.DataFrame, probability: float
    ) -> List[Dict[str, Any]]:
        shap_impacts = self._shap_probability_impacts(frame, probability)
        if shap_impacts is None:
            shap_impacts = self._occlusion_impacts(frame, probability)
        rows = []
        for d9_name, impact in shap_impacts.items():
            app_name, label, patient_value = self._describe(d9_name, clinical_data, frame)
            rows.append({
                "feature": app_name,
                "label": label,
                "patient_value": patient_value,
                "reference_value": self.medians.get(d9_name),
                "impact_percentage": round(float(impact), 2),
                "direction": "INCREASES_RISK" if impact > 0 else "PROTECTIVE",
            })
        rows.sort(key=lambda item: abs(item["impact_percentage"]), reverse=True)
        return rows

    def _describe(
        self, d9_name: str, clinical_data: Dict[str, Any], frame: pd.DataFrame
    ) -> Tuple[str, str, Any]:
        if d9_name in D9_TO_APP:
            app_name = D9_TO_APP[d9_name]
            value = clinical_data.get(app_name, frame.iloc[0][d9_name] if d9_name in frame.columns else None)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            return app_name, FEATURE_LABELS.get(app_name, d9_name), value
        if "_x_" in d9_name:
            left, right = d9_name.split("_x_", 1)
            left_label = FEATURE_LABELS.get(D9_TO_APP.get(left, left), left)
            right_label = FEATURE_LABELS.get(D9_TO_APP.get(right, right), right)
            product = frame.iloc[0][d9_name] if d9_name in frame.columns else None
            shown = None if pd.isna(product) else round(float(product), 2)
            return d9_name, f"{left_label} × {right_label}", shown
        return d9_name, d9_name, None

    def _shap_probability_impacts(
        self, frame: pd.DataFrame, probability: float
    ) -> Optional[Dict[str, float]]:
        try:
            signed, bias = _local_shap(self.pipeline, frame)
        except Exception:
            return None
        if not signed:
            return None
        total = bias + float(sum(signed.values()))
        rebuilt = float(1.0 / (1.0 + np.exp(-total)))
        if abs(rebuilt - probability) > 0.05:
            return None
        impacts: Dict[str, float] = {}
        for name, weight in signed.items():
            without = float(1.0 / (1.0 + np.exp(-(total - weight))))
            impacts[name] = (probability - without) * 100
        return impacts

    def _occlusion_impacts(self, frame: pd.DataFrame, probability: float) -> Dict[str, float]:
        impacts: Dict[str, float] = {}
        base_columns = [col for col in frame.columns if "_x_" not in col]
        for column in base_columns:
            altered = frame.copy()
            altered[column] = np.nan
            self._fill_interactions(altered)
            other = float(self.predict_proba(altered.loc[:, self.columns])[0])
            impacts[column] = (probability - other) * 100
        return impacts


def _positive_class_values(values: Any, width: int) -> np.ndarray:
    if isinstance(values, list):
        values = np.asarray(values[1] if len(values) > 1 else values[0])
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] == width + 1:
        values = values[:, :width]
    return values


def _shap_one_estimator(model: Any, sample: np.ndarray) -> Tuple[np.ndarray, float]:
    if model.__class__.__name__ == "CatBoostAdapter":
        model = model.estimator_
    if model.__class__.__name__ == "XGBClassifier":
        import xgboost as xgb

        contrib = np.asarray(model.get_booster().predict(xgb.DMatrix(sample), pred_contribs=True))
        return contrib[:, :-1], float(contrib[0, -1])
    import shap

    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(sample, check_additivity=False)
    matrix = _positive_class_values(raw, sample.shape[1])
    expected = np.asarray(explainer.expected_value).reshape(-1)
    bias = float(expected[1] if expected.size >= 2 else expected[0])
    return matrix, bias


def _local_shap(pipe: Any, frame: pd.DataFrame) -> Tuple[Dict[str, float], float]:
    pre = pipe.named_steps["preprocess"]
    inner = pipe.named_steps["model"]
    sample = np.asarray(pre.transform(frame))
    names = list(pre.get_feature_names_out())
    if inner.__class__.__name__ == "VotingClassifier":
        rows = []
        biases = []
        for estimator in inner.estimators_:
            values, bias = _shap_one_estimator(estimator, sample)
            rows.append(values[0])
            biases.append(bias)
        shap_row = np.mean(rows, axis=0)
        bias = float(np.mean(biases))
    else:
        values, bias = _shap_one_estimator(inner, sample)
        shap_row = values[0]
    if shap_row.shape[0] != len(names):
        raise RuntimeError("Largeur SHAP différente des variables transformées")
    _reproduction, improvement = _import_sources()
    totals: Dict[str, float] = {}
    for name, weight in zip(names, shap_row):
        original = improvement.original_feature(str(name), list(frame.columns))
        totals[original] = totals.get(original, 0.0) + float(weight)
    return totals, bias


def _patch_sklearn_compat(obj: Any) -> None:
    """Assure la compatibilité des transformateurs sklearn 1.6.x sur sklearn >= 1.8."""
    from sklearn.impute import SimpleImputer
    seen = set()
    stack = [obj]
    while stack:
        cur = stack.pop()
        if id(cur) in seen or cur is None:
            continue
        seen.add(id(cur))
        if isinstance(cur, SimpleImputer) and not hasattr(cur, "_fill_dtype") and hasattr(cur, "_fit_dtype"):
            cur._fill_dtype = cur._fit_dtype
        if hasattr(cur, "steps"):
            stack.extend(step for _, step in cur.steps)
        if hasattr(cur, "transformers_"):
            stack.extend(tr for _, tr, _ in cur.transformers_)
        if hasattr(cur, "transformers"):
            stack.extend(tr for _, tr, _ in cur.transformers)


def load_diabetes_model() -> Optional[DiabetesDetector]:
    if not ARTIFACT_PATH.exists():
        return None
    _prepare_unpickle()
    bundle = joblib.load(ARTIFACT_PATH)
    _patch_sklearn_compat(bundle.get("pipeline"))
    return DiabetesDetector(bundle)


def main() -> None:
    print("Entraînement du modèle diabète D9 (scripts DoctorAin inchangés)...", flush=True)
    bundle = fit_d9_bundle()
    save_bundle(bundle)


if __name__ == "__main__":
    main()
