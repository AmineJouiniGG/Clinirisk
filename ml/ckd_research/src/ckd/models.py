"""Reproducible estimators used for the CKD model comparison."""

from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ckd.preprocessing import build_preprocessor

RANDOM_STATE = 42


def _pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def build_models() -> dict[str, Pipeline | StackingClassifier]:
    """Create the baseline, required individual models, and requested stack."""
    random_forest = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgboost = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    catboost = CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=RANDOM_STATE,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )

    stack = StackingClassifier(
        estimators=[
            ("random_forest", _pipeline(random_forest)),
            ("xgboost", _pipeline(xgboost)),
            ("catboost", _pipeline(catboost)),
        ],
        final_estimator=LogisticRegression(max_iter=2000),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        stack_method="predict_proba",
        n_jobs=1,
    )
    return {
        "Logistic Regression": _pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "Random Forest": _pipeline(random_forest),
        "XGBoost": _pipeline(xgboost),
        "CatBoost": _pipeline(catboost),
        "Stacking": stack,
    }
