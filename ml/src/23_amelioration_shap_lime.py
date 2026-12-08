"""Amelioration de la reproduction Mahajan et al. (2024) sur D8, D9, D10, D11.

SHAP et LIME expliquent le modele. Ils ne changent pas le score a eux seuls.
Grad-CAM n'est pas utilise : ces quatre jeux sont tabulaires, pas des images.

Le gain vient d'un ensemble plus fort que les grilles courtes de la reproduction,
d'un choix de variables guide par SHAP, et d'un seuil de decision. Tout cela est
choisi sur le Training uniquement (validation croisee stratifiee). Le Test, le
meme decoupage 80/20 et la graine 42 que la reproduction, n'est lu qu'une fois
a la fin. Aucun reglage n'est choisi pour se rapprocher du tableau de l'article.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from doctorain_reproduction import (
    SEED,
    PAPER_ACC,
    CatBoostAdapter,
    get_split,
    load_data,
    make_preprocessor,
    measure,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "amelioration"
FIG = OUT / "figures"
MIN_FEATURES = 4
THRESHOLDS = np.round(np.arange(0.20, 0.81, 0.01), 2)


def author_best(dataset: str) -> tuple[float, list[str]]:
    scores = PAPER_ACC[dataset]
    best = float(max(scores.values()))
    names = [name for name, value in scores.items() if value == best]
    return best, names


def reproduction_best(dataset: str) -> float:
    path = ROOT / "results" / "comparaison_chercheurs_reproduction.csv"
    if not path.exists():
        return float("nan")
    table = pd.read_csv(path)
    rows = table[table["Dataset"] == dataset]
    if rows.empty:
        return float("nan")
    return float(rows["Notre_reproduction_Accuracy_%"].max())


def candidates() -> dict:
    return {
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
        ),
        "CatBoost": CatBoostAdapter(iterations=200, depth=6, learning_rate=0.05, random_seed=SEED),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_depth=6,
            random_state=SEED,
        ),
    }


def make_pipe(model, numeric: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline([
        ("preprocess", make_preprocessor(numeric, categorical)),
        ("model", model),
    ])


def cv_accuracy(model, frame: pd.DataFrame, target: np.ndarray, numeric, categorical, cv) -> float:
    pipe = make_pipe(model, numeric, categorical)
    scores = cross_val_score(pipe, frame, target, cv=cv, scoring="accuracy", n_jobs=1)
    return float(np.mean(scores))


def column_types(columns: list[str], numeric: list[str]) -> tuple[list[str], list[str]]:
    num = [col for col in numeric if col in columns]
    cat = [col for col in columns if col not in num]
    return num, cat


def original_feature(transformed: str, columns: list[str]) -> str:
    raw = transformed.split("__", 1)[1] if "__" in transformed else transformed
    matches = [col for col in columns if raw == col or raw.startswith(col + "_")]
    if not matches:
        return raw
    return max(matches, key=len)


def shap_ranking(pipe: Pipeline, frame: pd.DataFrame, target: np.ndarray) -> tuple[pd.Series, str]:
    """Mean absolute SHAP on a stratified training sample, summed back to original columns."""
    import shap

    pre = pipe.named_steps["preprocess"]
    inner = pipe.named_steps["model"]
    # sklearn ensembles also expose estimator_, which is the unfitted base tree.
    # Only the CatBoost adapter stores the fitted model under that name.
    model = inner.estimator_ if inner.__class__.__name__ == "CatBoostAdapter" else inner
    transformed_names = list(pre.get_feature_names_out())
    matrix = np.asarray(pre.transform(frame))
    rng = np.random.RandomState(SEED)
    take = min(400, len(frame))
    if take < len(frame):
        parts = []
        for label in np.unique(target):
            idx = np.flatnonzero(target == label)
            quota = max(1, int(round(take * len(idx) / len(target))))
            parts.append(rng.choice(idx, size=min(quota, len(idx)), replace=False))
        chosen = np.concatenate(parts)
        if len(chosen) > take:
            chosen = rng.choice(chosen, size=take, replace=False)
    else:
        chosen = np.arange(len(frame))
    sample = matrix[chosen]
    if model.__class__.__name__ == "XGBClassifier":
        # XGBoost 3 stores base_score as a bracketed string, which current SHAP cannot parse.
        # pred_contribs is XGBoost's own TreeSHAP.
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(sample), pred_contribs=True)
        values = np.asarray(contrib)[:, :-1]
        method = "SHAP XGBoost pred_contribs"
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample, check_additivity=False)
        method = "SHAP TreeExplainer"
    values = np.asarray(values)
    if isinstance(values, list):
        values = np.asarray(values[1] if len(values) > 1 else values[0])
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.shape[1] == len(transformed_names) + 1:
        values = values[:, : len(transformed_names)]
    if values.shape[1] != len(transformed_names):
        raise RuntimeError("SHAP width does not match transformed features")
    strength = np.mean(np.abs(values), axis=0)
    totals: dict[str, float] = {col: 0.0 for col in frame.columns}
    for name, weight in zip(transformed_names, strength):
        totals[original_feature(name, list(frame.columns))] += float(weight)
    ranking = pd.Series(totals).sort_values(ascending=False)
    return ranking, method


def permutation_ranking(pipe: Pipeline, frame: pd.DataFrame, target: np.ndarray) -> pd.Series:
    result = permutation_importance(
        pipe, frame, target, n_repeats=5, random_state=SEED, scoring="accuracy", n_jobs=1,
    )
    return pd.Series(result.importances_mean, index=frame.columns).sort_values(ascending=False)


def choose_columns(ranking: pd.Series, model, frame, target, numeric, categorical, cv) -> tuple[list[str], float]:
    ordered = list(ranking.index)
    full_score = cv_accuracy(model, frame, target, numeric, categorical, cv)
    sizes = {len(ordered)}
    if len(ordered) > MIN_FEATURES:
        sizes.add(max(MIN_FEATURES, int(round(len(ordered) * 0.75))))
        sizes.add(max(MIN_FEATURES, int(round(len(ordered) * 0.50))))
    best_cols = ordered
    best_score = full_score
    for size in sorted(sizes, reverse=True):
        if size == len(ordered):
            continue
        cols = ordered[:size]
        num, cat = column_types(cols, numeric)
        score = cv_accuracy(model, frame[cols], target, num, cat, cv)
        # Keep a smaller set only when train CV is strictly better.
        # Equal scores keep the larger set, which was tried first.
        if score > best_score + 1e-4:
            best_score = score
            best_cols = cols
    return best_cols, best_score


def maybe_interactions(ranking, model, frame, target, numeric, categorical, cv, baseline: float):
    top_numeric = [col for col in ranking.index if col in numeric][:3]
    if len(top_numeric) < 2:
        return frame, numeric, baseline, []
    extra = frame.copy()
    created = []
    for left, right in combinations(top_numeric, 2):
        name = f"{left}_x_{right}"
        extra[name] = pd.to_numeric(frame[left], errors="coerce") * pd.to_numeric(frame[right], errors="coerce")
        created.append(name)
    num = list(numeric) + created
    score = cv_accuracy(model, extra, target, num, categorical, cv)
    if score > baseline + 1e-4:
        return extra, num, score, created
    return frame, numeric, baseline, []


def best_threshold(pipe: Pipeline, frame: pd.DataFrame, target: np.ndarray, cv) -> tuple[float, float]:
    oof = cross_val_predict(pipe, frame, target, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    best_t = 0.5
    best_acc = -1.0
    for threshold in THRESHOLDS:
        acc = float(accuracy_score(target, (oof >= threshold).astype(int)))
        if acc > best_acc:
            best_acc = acc
            best_t = float(threshold)
    return best_t, best_acc


def save_shap_plot(dataset: str, ranking: pd.Series, method: str) -> None:
    shown = ranking.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(shown.index.astype(str), shown.values, color="#1f4e79")
    ax.set_xlabel("Mean |SHAP| on the training sample")
    ax.set_title(f"{dataset} — {method}")
    fig.tight_layout()
    fig.savefig(FIG / f"shap_{dataset}.png", dpi=140)
    plt.close(fig)


def lime_rows(pipe, x_train, x_test, y_test, pred, proba, numeric, categorical, dataset: str) -> list[dict]:
    import lime.lime_tabular as lime_tabular

    columns = list(x_train.columns)
    cat_maps: dict[str, dict] = {}
    inv_maps: dict[str, dict] = {}
    encoded = x_train.copy()
    medians = {}
    for col in numeric:
        values = pd.to_numeric(x_train[col], errors="coerce")
        medians[col] = float(values.median()) if values.notna().any() else 0.0
        encoded[col] = values.fillna(medians[col])
    for col in categorical:
        labels = sorted(x_train[col].astype(str).fillna("missing").unique())
        cat_maps[col] = {label: i for i, label in enumerate(labels)}
        inv_maps[col] = {i: label for label, i in cat_maps[col].items()}
        encoded[col] = x_train[col].astype(str).fillna("missing").map(cat_maps[col]).astype(float)

    def predict_fn(data: np.ndarray) -> np.ndarray:
        built = pd.DataFrame(data, columns=columns)
        for col in numeric:
            built[col] = pd.to_numeric(built[col], errors="coerce")
        for col in categorical:
            codes = pd.to_numeric(built[col], errors="coerce").fillna(0).round().astype(int)
            codes = codes.clip(0, max(inv_maps[col]) if inv_maps[col] else 0)
            built[col] = codes.map(inv_maps[col]).fillna("missing")
        return pipe.predict_proba(built)

    explainer = lime_tabular.LimeTabularExplainer(
        encoded.to_numpy(dtype=float),
        feature_names=columns,
        class_names=["class_0", "class_1"],
        categorical_features=[columns.index(col) for col in categorical],
        categorical_names={columns.index(col): [inv_maps[col][i] for i in range(len(inv_maps[col]))] for col in categorical},
        discretize_continuous=True,
        random_state=SEED,
        mode="classification",
    )
    wanted = []
    for kind, mask in (
        ("false_negative", (y_test == 1) & (pred == 0)),
        ("false_positive", (y_test == 0) & (pred == 1)),
        ("true_positive", (y_test == 1) & (pred == 1)),
    ):
        hits = np.flatnonzero(mask)
        if len(hits):
            wanted.append((kind, int(hits[0])))
    if not wanted:
        wanted.append(("test_row", 0))

    rows = []
    test_encoded = x_test.copy()
    for col in numeric:
        test_encoded[col] = pd.to_numeric(x_test[col], errors="coerce").fillna(medians[col])
    for col in categorical:
        test_encoded[col] = x_test[col].astype(str).fillna("missing").map(cat_maps[col]).fillna(0).astype(float)
    for kind, local_index in wanted[:3]:
        explanation = explainer.explain_instance(
            test_encoded.iloc[local_index].to_numpy(dtype=float),
            predict_fn,
            num_features=min(8, len(columns)),
            num_samples=400,
        )
        text = "; ".join(f"{name} ({weight:+.3f})" for name, weight in explanation.as_list())
        rows.append({
            "Dataset": dataset,
            "Case": kind,
            "Test_index": int(x_test.index[local_index]),
            "y_true": int(y_test[local_index]),
            "y_pred": int(pred[local_index]),
            "P_positive": round(float(proba[local_index]), 4),
            "LIME": text,
        })
    return rows


def write_report(summary: pd.DataFrame, shap_table: pd.DataFrame) -> None:
    lines = [
        "# DoctorAin — amélioration après la reproduction",
        "",
        "Comparaison avec le **meilleur** accuracy du tableau 3 de Mahajan et al. (2024),",
        "sur le même découpage que la reproduction : 80 % / 20 %, stratifié, graine 42.",
        "Le Test n'a servi ni à choisir le modèle, ni les variables, ni le seuil.",
        "",
        "## Ce qui a été ajouté",
        "",
        "- Cinq modèles plus riches que les grilles à deux valeurs de la reproduction : LightGBM, XGBoost, CatBoost, Extra Trees, HistGradientBoosting.",
        "- Vote souple des trois meilleurs, retenu seulement s'il améliore la validation croisée du Training.",
        "- SHAP (importance globale) pour proposer un sous-ensemble de variables. Le sous-ensemble n'est gardé que si la validation croisée du Training monte.",
        "- Produits des trois variables numériques les plus importantes, gardés seulement si la validation croisée monte.",
        "- Seuil de décision choisi sur les probabilités hors-fold du Training, pas sur le Test.",
        "- LIME pour expliquer trois cas du Test (faux négatif, faux positif, vrai positif) après que le modèle est figé.",
        "- Grad-CAM n'est pas appliqué : D8–D11 sont des tableaux. Grad-CAM sert aux réseaux de convolution sur des images (par exemple D16 de l'article, hors de ce projet).",
        "",
        "## Résultats sur le Test",
        "",
        "| Jeu | Meilleur article | Meilleure reproduction | Amélioration | Écart vs article (points) | Modèle retenu | Seuil |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.Dataset} | {row.Author_best_accuracy:.2f} % | {row.Reproduction_best_accuracy:.2f} % | "
            f"{row.Improved_accuracy:.2f} % | {row.Delta_vs_author:+.2f} | {row.Model} | {row.Threshold:.2f} |"
        )
    lines.extend([
        "",
        "Un écart positif veut dire que l'amélioration dépasse le meilleur chiffre publié pour ce jeu.",
        "Les six métriques détaillées sont dans `results/amelioration/comparaison_auteur_amelioration.csv`.",
        "",
        "## Variables mises en avant par SHAP",
        "",
    ])
    for dataset, block in shap_table.groupby("Dataset", sort=False):
        top = ", ".join(f"{name} ({value:.4f})" for name, value in zip(block["Feature"].head(5), block["Mean_abs_SHAP"].head(5)))
        lines.append(f"- **{dataset}** : {top}")
    lines.extend([
        "",
        "Les graphiques sont dans `results/amelioration/figures/`.",
        "Les explications locales sont dans `results/amelioration/lime_explanations.csv`.",
        "",
        "## Lecture honnête",
        "",
        "- D8 et D10 contiennent des profils identiques des deux côtés du découpage. Une accuracy très haute sur ces jeux ne prouve pas une meilleure détection clinique. Le rapport de reproduction donne déjà les effectifs de ce recouvrement.",
        "- D9 (Pima) n'a pas ce recouvrement. C'est le jeu le plus crédible pour dire qu'une amélioration généralise.",
        "- D11 décrit la rétinopathie diabétique, pas le diagnostic du diabète.",
        "- SHAP et LIME rendent le modèle lisible. Le score ne monte que si le modèle, les variables ou le seuil sont meilleurs, et seulement quand la validation croisée du Training le confirme.",
        "",
        "Source : Mahajan et al., Health and Technology 14 (2024), DOI 10.1007/s12553-024-00835-w, tableau 3.",
        "",
    ])
    (ROOT / "RAPPORT_AMELIORATION.md").write_text("\n".join(lines), encoding="utf-8")


def run_dataset(dataset: str) -> tuple[dict, pd.DataFrame, list[dict]]:
    started = time.monotonic()
    x_all, y, groups, numeric, categorical, audit = load_data(dataset, "missing")
    train_idx, test_idx, cv = get_split(x_all, y, groups, "paper_like")
    print(f"\n===== {dataset} train={len(train_idx)} test={len(test_idx)} features={x_all.shape[1]} =====", flush=True)

    scored = []
    for name, model in candidates().items():
        score = cv_accuracy(model, x_all.iloc[train_idx], y[train_idx], numeric, categorical, cv)
        scored.append((name, score))
        print(f"  CV {name:22s} {score * 100:6.2f}%", flush=True)
    scored.sort(key=lambda item: (-item[1], item[0]))
    guide_name = scored[0][0]
    guide = candidates()[guide_name]
    guide_pipe = make_pipe(guide, numeric, categorical)
    guide_pipe.fit(x_all.iloc[train_idx], y[train_idx])

    try:
        ranking, method = shap_ranking(guide_pipe, x_all.iloc[train_idx], y[train_idx])
    except Exception as exc:
        print(f"  SHAP indisponible ({exc}); repli sur la permutation.", flush=True)
        ranking = permutation_ranking(guide_pipe, x_all.iloc[train_idx], y[train_idx])
        method = "permutation_importance"
    save_shap_plot(dataset, ranking, method)
    print("  SHAP:", ", ".join(f"{name}={value:.4f}" for name, value in ranking.head(5).items()), flush=True)

    kept, kept_score = choose_columns(
        ranking, guide, x_all.iloc[train_idx], y[train_idx], numeric, categorical, cv,
    )
    work = x_all[kept].copy()
    num, cat = column_types(kept, numeric)
    work_train = work.iloc[train_idx]
    work, num, kept_score, created = maybe_interactions(
        ranking, guide, work_train, y[train_idx], num, cat, cv, kept_score,
    )
    # maybe_interactions receives the training frame only. Rebuild the full frame
    # with the same columns so the test rows receive the same products.
    if created:
        full = x_all[kept].copy()
        for name in created:
            left, right = name.split("_x_", 1)
            full[name] = pd.to_numeric(full[left], errors="coerce") * pd.to_numeric(full[right], errors="coerce")
        work_all = full
    else:
        work_all = x_all[kept].copy()
    num, cat = column_types(list(work_all.columns), num)
    print(f"  Variables gardees: {len(work_all.columns)}/{x_all.shape[1]} interactions={created or 'aucune'}", flush=True)

    catalog = candidates()
    same_features = (not created) and set(map(str, work_all.columns)) == set(map(str, x_all.columns))
    if same_features:
        final_scores = list(scored)
        print("  Meme matrice de variables: les scores CV deja calcules sont reutilises.", flush=True)
    else:
        final_scores = []
        for name, _old in scored:
            score = cv_accuracy(catalog[name], work_all.iloc[train_idx], y[train_idx], num, cat, cv)
            final_scores.append((name, score))
            print(f"  CV final {name:22s} {score * 100:6.2f}%", flush=True)
    final_scores.sort(key=lambda item: (-item[1], item[0]))
    top3 = final_scores[:3]
    vote = VotingClassifier(
        estimators=[(name, catalog[name]) for name, _score in top3],
        voting="soft",
        n_jobs=1,
    )
    vote_score = cv_accuracy(vote, work_all.iloc[train_idx], y[train_idx], num, cat, cv)
    print(f"  CV vote {', '.join(name for name, _s in top3)} {vote_score * 100:6.2f}%", flush=True)
    winner_name, winner_score = final_scores[0]
    winner = catalog[winner_name]
    if vote_score > winner_score + 1e-4:
        winner_name = "Vote(" + "+".join(name for name, _s in top3) + ")"
        winner = vote
        winner_score = vote_score

    chosen = make_pipe(winner, num, cat)
    threshold, oof_acc = best_threshold(chosen, work_all.iloc[train_idx], y[train_idx], cv)
    chosen.fit(work_all.iloc[train_idx], y[train_idx])
    proba = chosen.predict_proba(work_all.iloc[test_idx])[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = measure(y[test_idx], pred, proba)
    paper, paper_names = author_best(dataset)
    reproduced = reproduction_best(dataset)
    print(
        f"  TEST {winner_name} seuil={threshold:.2f} accuracy={metrics['Accuracy']:.2f}% "
        f"article={paper:.2f}% reproduction={reproduced:.2f}%",
        flush=True,
    )

    lime_out: list[dict] = []
    try:
        lime_out = lime_rows(
            chosen,
            work_all.iloc[train_idx],
            work_all.iloc[test_idx],
            y[test_idx],
            pred,
            proba,
            num,
            cat,
            dataset,
        )
    except Exception as exc:
        print(f"  LIME non calcule: {exc}", flush=True)
        lime_out = [{"Dataset": dataset, "Case": "error", "LIME": str(exc)}]

    overlaps = int(np.isin(groups[test_idx], groups[train_idx]).sum())
    row = {
        "Dataset": dataset,
        "Model": winner_name,
        "SHAP_guide_model": guide_name,
        "Explanation_method": method,
        "Author_best_accuracy": paper,
        "Author_best_models": " | ".join(paper_names),
        "Reproduction_best_accuracy": reproduced,
        "Improved_accuracy": metrics["Accuracy"],
        "Delta_vs_author": round(metrics["Accuracy"] - paper, 4),
        "Delta_vs_reproduction": round(metrics["Accuracy"] - reproduced, 4),
        "Beats_author": bool(metrics["Accuracy"] > paper),
        "CV_accuracy_at_0.5": round(winner_score * 100, 4),
        "OOF_accuracy_at_threshold": round(oof_acc * 100, 4),
        "Threshold": threshold,
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1": metrics["F1"],
        "ROC_AUC": metrics["ROC_AUC"],
        "AUPRC": metrics["AUPRC_trapezoid"],
        "TN": metrics["TN"],
        "FP": metrics["FP"],
        "FN": metrics["FN"],
        "TP": metrics["TP"],
        "N_train": len(train_idx),
        "N_test": len(test_idx),
        "N_features_kept": int(work_all.shape[1]),
        "Features_kept": ", ".join(map(str, work_all.columns)),
        "Interactions": ", ".join(created),
        "Test_profiles_overlap": overlaps,
        "N_rows_audit": audit["N_rows"],
        "Runtime_sec": round(time.monotonic() - started, 1),
    }
    shap_out = pd.DataFrame({
        "Dataset": dataset,
        "Feature": ranking.index.astype(str),
        "Mean_abs_SHAP": ranking.values,
        "Kept": [feature in set(map(str, work_all.columns)) for feature in ranking.index.astype(str)],
    })
    return row, shap_out, lime_out


def main(argv=None) -> None:
    warnings.filterwarnings("ignore")
    datasets = ["D8", "D9", "D10", "D11"]
    if argv:
        datasets = [item.strip().upper() for item in argv]
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows, shap_parts, lime_parts = [], [], []
    for dataset in datasets:
        row, shap_out, lime_out = run_dataset(dataset)
        rows.append(row)
        shap_parts.append(shap_out)
        lime_parts.extend(lime_out)
        pd.DataFrame(rows).to_csv(OUT / "comparaison_auteur_amelioration.csv", index=False)
        pd.concat(shap_parts, ignore_index=True).to_csv(OUT / "shap_importance.csv", index=False)
        pd.DataFrame(lime_parts).to_csv(OUT / "lime_explanations.csv", index=False)
    summary = pd.DataFrame(rows)
    shap_table = pd.concat(shap_parts, ignore_index=True)
    write_report(summary, shap_table)
    meta = {
        "UTC": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "split": "train_test_split 80/20 stratify random_state=42",
        "selection": "StratifiedKFold 5 on training only; test used once",
        "threshold": "argmax accuracy on out-of-fold training probabilities",
        "gradcam": "not applicable to tabular D8-D11",
        "datasets": datasets,
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nTermine.", OUT, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
