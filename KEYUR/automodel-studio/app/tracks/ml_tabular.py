"""Track 1 — Classical Tabular ML.

Automatically builds a scikit-learn ColumnTransformer (StandardScaler +
OneHotEncoder + imputer), trains and cross-validates candidate models
(Logistic Regression / Ridge, Random Forest, Gradient Boosting / XGBoost),
selects the winner by F1/ROC-AUC (classification) or RMSE/R² (regression),
and saves model.pkl + feature importance + confusion matrix.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor


class TabularMLResult:
    def __init__(self, job_dir: Path):
        self.job_dir = job_dir
        self.is_classification: bool = True
        self.winner_name: str = ""
        self.metrics: dict[str, float] = {}
        self.cv_scores: dict[str, list[float]] = {}
        self.feature_importance: dict[str, float] = {}
        self.confusion_matrix: Optional[list[list[int]]] = None
        self.model_path: str = ""
        self.preprocessor_path: str = ""
        self.target_column: str = ""
        self.feature_columns: list[str] = []
        self.classes: list[str] = []
        self.train_log: list[dict] = []

    def to_dict(self) -> dict:
        return _clean({
            "is_classification": self.is_classification,
            "winner": self.winner_name,
            "metrics": self.metrics,
            "cv_scores": {k: [round(v, 4) for v in vals] for k, vals in self.cv_scores.items()},
            "feature_importance": self.feature_importance,
            "confusion_matrix": self.confusion_matrix,
            "model_path": self.model_path,
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
            "classes": self.classes,
        })


def _clean(obj):
    """Recursively replace NaN/inf with None so the result is JSON-safe
    (Starlette's JSONResponse uses allow_nan=False)."""
    import math
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])


def _candidate_models(is_classification: bool) -> dict[str, Any]:
    if is_classification:
        return {
            "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
            "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
        }
    return {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }


def run(job_dir: Path, profile, intent, hardware, log=print) -> TabularMLResult:
    """Execute the classical tabular ML track."""
    job_dir = Path(job_dir)
    result = TabularMLResult(job_dir)
    t0 = time.time()

    train = pd.read_csv(profile.train_path)
    val = pd.read_csv(profile.val_path)
    test = pd.read_csv(profile.test_path)
    target = profile.target_column
    result.target_column = target
    result.feature_columns = profile.feature_columns

    y_train = train[target]
    is_classification = y_train.dtype == object or y_train.nunique() <= 20
    result.is_classification = is_classification
    if is_classification:
        # Keep numeric targets (e.g. 0/1) as ints so sklearn metrics and
        # /predict responses use native labels; only cast genuinely
        # non-numeric targets to str.
        if pd.api.types.is_numeric_dtype(y_train):
            y_train = y_train.astype(int)
            y_val = val[target].astype(int)
            y_test = test[target].astype(int)
            result.classes = [str(c) for c in sorted(y_train.unique())]
        else:
            y_train = y_train.astype(str)
            y_val = val[target].astype(str)
            y_test = test[target].astype(str)
            result.classes = [str(c) for c in sorted(y_train.unique())]
    else:
        y_train = y_train.astype(float)
        y_val = val[target].astype(float)
        y_test = test[target].astype(float)

    X_train = train[profile.feature_columns]
    X_val = val[profile.feature_columns]
    X_test = test[profile.feature_columns]

    num_cols = [c for c in profile.feature_columns if profile.columns.get(c) == "numeric"]
    cat_cols = [c for c in profile.feature_columns if profile.columns.get(c) in ("categorical", "text", "other")]
    log(f"[ml_tabular] features: {len(num_cols)} numeric, {len(cat_cols)} categorical; "
        f"task={'classification' if is_classification else 'regression'}; "
        f"train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    preprocessor = _build_preprocessor(num_cols, cat_cols)
    candidates = _candidate_models(is_classification)

    # Cross-validation on the training set
    cv_metric = "f1" if is_classification else "neg_root_mean_squared_error"
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        try:
            scores = cross_val_score(pipe, X_train, y_train, cv=min(5, y_train.nunique()),
                                     scoring=cv_metric, n_jobs=-1)
            result.cv_scores[name] = scores.tolist()
            log(f"[ml_tabular] CV {name}: {cv_metric}={scores.mean():.4f} (+/- {scores.std():.4f})")
        except Exception as exc:  # noqa: BLE001
            log(f"[ml_tabular] CV {name} failed: {exc}")
            result.cv_scores[name] = [0.0]

    # Train all candidates on train, evaluate on val to pick the winner
    val_scores: dict[str, float] = {}
    trained: dict[str, Pipeline] = {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        trained[name] = pipe
        y_val_pred = pipe.predict(X_val)
        if is_classification:
            val_scores[name] = f1_score(y_val, y_val_pred, average="macro", zero_division=0)
        else:
            val_scores[name] = -float(mean_squared_error(y_val, y_val_pred))
        log(f"[ml_tabular] val {name}: score={val_scores[name]:.4f}")

    winner_name = max(val_scores, key=val_scores.get)
    winner = trained[winner_name]
    result.winner_name = winner_name
    log(f"[ml_tabular] winner: {winner_name} (val score {val_scores[winner_name]:.4f})")

    # Final evaluation on held-out test
    y_test_pred = winner.predict(X_test)
    if is_classification:
        result.metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
            "precision": round(float(precision_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)), 4),
        }
        try:
            if len(result.classes) == 2:
                result.metrics["roc_auc"] = round(float(roc_auc_score(y_test, y_test_pred)), 4)
            else:
                from sklearn.metrics import roc_auc_score as _roc
                proba = winner.predict_proba(X_test)
                result.metrics["roc_auc"] = round(float(_roc(y_test, proba, multi_class="ovr", average="macro")), 4)
        except Exception:  # noqa: BLE001
            pass
        # labels must match the native dtype of y_test (int for numeric targets)
        cm_labels = ([int(c) for c in result.classes]
                     if pd.api.types.is_numeric_dtype(y_test) else result.classes)
        cm = confusion_matrix(y_test, y_test_pred, labels=cm_labels)
        result.confusion_matrix = cm.tolist()
    else:
        rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        result.metrics = {
            "rmse": round(rmse, 4),
            "mae": round(float(mean_absolute_error(y_test, y_test_pred)), 4),
            "r2": round(float(r2_score(y_test, y_test_pred)), 4),
        }

    # Feature importance (from the final estimator inside the pipeline)
    final = winner.named_steps["model"]
    importances: dict[str, float] = {}
    if hasattr(final, "feature_importances_"):
        prep = winner.named_steps["prep"]
        n_features = prep.transform(X_test).shape[1]
        # Map back: numeric cols keep names; one-hot expands categoricals
        names = list(num_cols)
        for c in cat_cols:
            cats = [str(x) for x in final.classes_[0]] if hasattr(final, "classes_") else []
            # Use the onehot encoder's categories
            ohe = prep.named_transformers_["cat"].named_steps["onehot"]
            for cat in ohe.categories_[cat_cols.index(c)]:
                names.append(f"{c}={cat}")
        if len(names) == n_features:
            for n, imp in zip(names, final.feature_importances_):
                importances[str(n)] = round(float(imp), 4)
    elif hasattr(final, "coef_"):
        prep = winner.named_steps["prep"]
        n_features = prep.transform(X_test).shape[1]
        names = list(num_cols)
        ohe = prep.named_transformers_["cat"].named_steps["onehot"]
        for c in cat_cols:
            for cat in ohe.categories_[cat_cols.index(c)]:
                names.append(f"{c}={cat}")
        coefs = np.abs(final.coef_).ravel()
        if len(names) == len(coefs):
            for n, c in zip(names, coefs):
                importances[str(n)] = round(float(c), 4)
    if importances:
        importances = dict(sorted(importances.items(), key=lambda kv: -kv[1])[:15])
    result.feature_importance = importances

    # Persist artifacts
    artifacts = job_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    result.model_path = str(artifacts / "model.pkl")
    with open(result.model_path, "wb") as fh:
        pickle.dump(winner, fh)
    result.preprocessor_path = str(artifacts / "preprocessor.pkl")
    with open(result.preprocessor_path, "wb") as fh:
        pickle.dump(preprocessor, fh)
    (artifacts / "feature_importance.json").write_text(json.dumps(importances, indent=2))
    if result.confusion_matrix:
        (artifacts / "confusion_matrix.json").write_text(json.dumps(
            {"labels": result.classes, "matrix": result.confusion_matrix}, indent=2))

    result.train_log = [{"stage": "cv+train", "seconds": round(time.time() - t0, 2)}]
    log(f"[ml_tabular] done in {time.time() - t0:.1f}s — metrics={result.metrics}")
    return result
