from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None  # type: ignore

from src.features import FeatureEngineer, FeatureEngineeringConfig


@dataclass(frozen=True)
class TrainConfig:
    random_seed: int = 42
    test_size: float = 0.2
    n_splits_cv: int = 5
    n_iter_search: int = 25
    use_smote: bool = False


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    categorical_pipeline = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_pipeline), numeric_features),
            ("cat", Pipeline(categorical_pipeline), categorical_features),
        ],
        remainder="drop",
    )


def _base_pipeline(estimator, X: pd.DataFrame, cfg: TrainConfig) -> ImbPipeline:
    steps: list[tuple[str, Any]] = [
        ("feat", FeatureEngineer(FeatureEngineeringConfig())),
        ("preprocess", build_preprocessor(X)),
    ]
    if cfg.use_smote:
        steps.append(("smote", SMOTE(random_state=cfg.random_seed)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def candidate_models(cfg: TrainConfig) -> list[tuple[str, Any, dict[str, Any]]]:
    models: list[tuple[str, Any, dict[str, Any]]] = []

    # Logistic Regression (strong baseline, interpretable, fast)
    models.append(
        (
            "LogisticRegression",
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=cfg.random_seed),
            {
                "model__C": np.logspace(-3, 2, 20),
                "model__solver": ["lbfgs"],
            },
        )
    )

    # Decision Tree (non-linear, interpretable, can overfit)
    models.append(
        (
            "DecisionTree",
            DecisionTreeClassifier(class_weight="balanced", random_state=cfg.random_seed),
            {
                "model__max_depth": [None, 2, 3, 4, 5, 6, 8, 10],
                "model__min_samples_split": [2, 5, 10, 20],
                "model__min_samples_leaf": [1, 2, 4, 8],
            },
        )
    )

    # Random Forest (robust, handles non-linearity, feature importance)
    models.append(
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=cfg.random_seed, n_jobs=-1
            ),
            {
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", "log2", None],
            },
        )
    )

    # SVM (good margin-based classifier; can be strong with proper scaling)
    models.append(
        (
            "SVM_RBF",
            SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=cfg.random_seed),
            {
                "model__C": np.logspace(-2, 2, 20),
                "model__gamma": ["scale", "auto"],
            },
        )
    )

    # Gradient Boosting (strong non-linear ensemble baseline)
    models.append(
        (
            "GradientBoosting",
            GradientBoostingClassifier(random_state=cfg.random_seed),
            {
                "model__n_estimators": [100, 200, 400],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.7, 0.9, 1.0],
            },
        )
    )

    # XGBoost (often top performer on tabular data)
    if XGBClassifier is not None:
        models.append(
            (
                "XGBoost",
                XGBClassifier(
                    random_state=cfg.random_seed,
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=3,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=1.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_jobs=-1,
                ),
                {
                    "model__max_depth": [2, 3, 4, 5],
                    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__colsample_bytree": [0.7, 0.85, 1.0],
                    "model__reg_lambda": [0.1, 1.0, 5.0, 10.0],
                },
            )
        )

    return models


def tune_and_evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: TrainConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_seed, stratify=y
    )

    cv = StratifiedKFold(n_splits=cfg.n_splits_cv, shuffle=True, random_state=cfg.random_seed)

    rows: list[dict[str, Any]] = []
    best_overall: dict[str, Any] | None = None

    for model_name, estimator, param_dist in candidate_models(cfg):
        pipe = _base_pipeline(estimator, X_train, cfg)
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            n_iter=cfg.n_iter_search,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            random_state=cfg.random_seed,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)

        best = search.best_estimator_
        y_pred = best.predict(X_test)

        metrics = {
            "model_name": model_name,
            "cv_best_f1": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "best_params": search.best_params_,
            "best_estimator": best,
        }
        rows.append(metrics)

        if best_overall is None or metrics["test_f1"] > best_overall["test_f1"]:
            best_overall = metrics

    results = pd.DataFrame(rows).sort_values(["test_f1", "test_accuracy"], ascending=False).reset_index(drop=True)
    assert best_overall is not None
    return results, best_overall
