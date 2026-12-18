"""Track 6 — Autonomous Code-Gen + Traceback Self-Repair (powered by autollm-coder-3b).

Architecture (Minimal-Surface Contract):
  Instead of forcing the 3B model to write ~120 lines of error-prone file I/O,
  pickle serialization, and dual-script FastAPI serving boilerplate, Studio
  generates the deterministic data-loader (`train_custom.py`) and FastAPI/CLI
  inference wrapper (`infer_custom.py`), while `autollm-coder-3b` focuses 100%
  of its generation budget on a ~25-35 line `build_and_train(...)` function in
  `custom_model.py` (feature engineering, preprocessing Pipeline, estimator,
  and validation evaluation).

  On any syntax/runtime/inference-smoke failure, Studio preserves the top stack
  frame + exception (`_trim_traceback`) and feeds `custom_model.py` back to
  `autollm-coder-3b` (`REPAIR TASK`) for up to 6 self-repair iterations.
"""
from __future__ import annotations

import ast
import json
import math
import os
import py_compile
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.core import ollama_client

SYSTEM_PROMPT = (
    "You are AutoLLM Architect, an expert autonomous ML software engineer. "
    "Given a user prompt, dataset schema/fact sheet, and hardware profile (or a traceback/optimization report), "
    "write a clean, complete `build_and_train(train_df, val_df, feature_cols, target_col)` function "
    "using scikit-learn Pipelines with real domain feature engineering via FunctionTransformer inside the Pipeline, "
    "proper missing-value imputation, categorical encoding, multi-algorithm benchmarking, and hyperparameter tuning on `val_df`."
)

_CODEGEN_MAX_TOKENS = 3500


@dataclass
class CodeGenResult:
    train_script_path: str = ""
    infer_script_path: str = ""
    artifacts_dir: str = ""
    attempts: int = 0
    repaired: bool = False
    repair_history: list[dict[str, Any]] = field(default_factory=list)
    optimization_history: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    sample_payload: dict[str, Any] = field(default_factory=dict)
    sample_prediction: dict[str, Any] = field(default_factory=dict)
    model_files: dict[str, str] = field(default_factory=dict)


def _installed_packages() -> list[str]:
    import importlib
    pkgs = []
    for name in ("pandas", "numpy", "scikit-learn", "torch", "scipy", "lightgbm", "xgboost", "statsmodels"):
        mod_name = "sklearn" if name == "scikit-learn" else name
        try:
            importlib.import_module(mod_name)
            pkgs.append(name)
        except Exception:  # noqa: BLE001
            pass
    return pkgs


def _build_fact_sheet(
    prompt: str,
    profile,
    intent,
    hardware,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Build exact dataset summary, metadata dict, and sample inference payload."""
    sample_payload: dict[str, Any] = {}
    sample_rows: list[dict[str, Any]] = []
    target_samples: list[Any] = []
    data_paths: dict[str, Optional[str]] = {
        "raw_path": getattr(profile, "path", None) if profile else None,
        "train_path": getattr(profile, "train_path", None) if profile else None,
        "val_path": getattr(profile, "val_path", None) if profile else None,
        "test_path": getattr(profile, "test_path", None) if profile else None,
    }

    if profile is not None:
        src_path = profile.test_path or profile.cleaned_path or profile.path
        if src_path and Path(src_path).exists() and str(src_path).endswith(".csv"):
            try:
                import pandas as pd
                df = pd.read_csv(src_path, nrows=100)
                sample_rows = df.head(3).to_dict("records")
                if profile.target_column and profile.target_column in df.columns:
                    target_samples = [
                        v.item() if hasattr(v, "item") else v
                        for v in df[profile.target_column].dropna().unique()[:10]
                    ]
                if not df.empty:
                    row0 = df.iloc[0].to_dict()
                    for c in profile.feature_columns or list(df.columns):
                        if c == profile.target_column or c in (profile.drop_columns or []):
                            continue
                        v = row0.get(c)
                        if v is not None and not (isinstance(v, float) and math.isnan(v)):
                            sample_payload[c] = v.item() if hasattr(v, "item") else v
                        elif profile.columns.get(c) == "numeric":
                            sample_payload[c] = 0.0
                        else:
                            sample_payload[c] = "unknown"
            except Exception:  # noqa: BLE001
                pass

    if not sample_payload:
        sample_payload = {"prompt": prompt}

    feat_cols = getattr(profile, "feature_columns", []) if profile else []
    col_types = getattr(profile, "columns", {}) if profile else {}
    num_cols = [c for c in feat_cols if col_types.get(c) == "numeric"]
    cat_cols = [c for c in feat_cols if col_types.get(c) != "numeric"]

    meta = {
        "user_prompt": prompt,
        "intent_domain": getattr(intent, "domain", "general"),
        "intent_task": getattr(intent, "task_type", "classification"),
        "schema_type": getattr(profile, "schema", "NONE") if profile else "NONE",
        "row_count": getattr(profile, "row_count", 0) if profile else 0,
        "columns": col_types,
        "target_column": getattr(profile, "target_column", None) if profile else None,
        "target_sample_values": target_samples,
        "drop_columns": getattr(profile, "drop_columns", []) if profile else [],
        "feature_columns": feat_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "class_imbalance_ratio": getattr(profile, "class_imbalance_ratio", 1.0) if profile else 1.0,
        "missing_value_pct": getattr(profile, "missing_value_pct", 0.0) if profile else 0.0,
        "sample_rows": sample_rows,
        "data_paths": {k: (str(v).replace("\\", "/") if v else None) for k, v in data_paths.items()},
        "installed_packages": _installed_packages(),
        "hardware": hardware.to_dict() if hardware else {},
    }
    # Build a compact LLM-facing Fact Sheet so wide schemas (e.g. 80+ columns)
    # stay well within local context limits; full `meta` is still returned for wrappers.
    wide = len(feat_cols) > 20
    fact_meta: dict[str, Any] = {
        "user_prompt": meta["user_prompt"],
        "intent_domain": meta["intent_domain"],
        "intent_task": meta["intent_task"],
        "schema_type": meta["schema_type"],
        "row_count": meta["row_count"],
        "target_column": meta["target_column"],
        "target_sample_values": meta["target_sample_values"],
        "drop_columns": meta["drop_columns"],
        "class_imbalance_ratio": meta["class_imbalance_ratio"],
        "missing_value_pct": meta["missing_value_pct"],
        "sample_rows": sample_rows[:1] if wide else sample_rows[:2],
        "installed_packages": meta["installed_packages"],
        "hardware": meta["hardware"],
    }
    if not wide:
        fact_meta["columns"] = col_types
    return json.dumps(fact_meta, separators=(",", ":"), default=str), sample_payload, meta


_SKLEARN_IMPORTS: dict[str, str] = {
    "ColumnTransformer": "from sklearn.compose import ColumnTransformer",
    "make_column_selector": "from sklearn.compose import make_column_selector",
    "TransformedTargetRegressor": "from sklearn.compose import TransformedTargetRegressor",
    "RandomForestRegressor": "from sklearn.ensemble import RandomForestRegressor",
    "RandomForestClassifier": "from sklearn.ensemble import RandomForestClassifier",
    "ExtraTreesRegressor": "from sklearn.ensemble import ExtraTreesRegressor",
    "ExtraTreesClassifier": "from sklearn.ensemble import ExtraTreesClassifier",
    "GradientBoostingRegressor": "from sklearn.ensemble import GradientBoostingRegressor",
    "GradientBoostingClassifier": "from sklearn.ensemble import GradientBoostingClassifier",
    "HistGradientBoostingRegressor": "from sklearn.ensemble import HistGradientBoostingRegressor",
    "HistGradientBoostingClassifier": "from sklearn.ensemble import HistGradientBoostingClassifier",
    "AdaBoostRegressor": "from sklearn.ensemble import AdaBoostRegressor",
    "AdaBoostClassifier": "from sklearn.ensemble import AdaBoostClassifier",
    "StackingRegressor": "from sklearn.ensemble import StackingRegressor",
    "StackingClassifier": "from sklearn.ensemble import StackingClassifier",
    "VotingRegressor": "from sklearn.ensemble import VotingRegressor",
    "VotingClassifier": "from sklearn.ensemble import VotingClassifier",
    "SimpleImputer": "from sklearn.impute import SimpleImputer",
    "Ridge": "from sklearn.linear_model import Ridge",
    "Lasso": "from sklearn.linear_model import Lasso",
    "ElasticNet": "from sklearn.linear_model import ElasticNet",
    "LogisticRegression": "from sklearn.linear_model import LogisticRegression",
    "KNeighborsRegressor": "from sklearn.neighbors import KNeighborsRegressor",
    "KNeighborsClassifier": "from sklearn.neighbors import KNeighborsClassifier",
    "MLPRegressor": "from sklearn.neural_network import MLPRegressor",
    "MLPClassifier": "from sklearn.neural_network import MLPClassifier",
    "Pipeline": "from sklearn.pipeline import Pipeline",
    "FunctionTransformer": "from sklearn.preprocessing import FunctionTransformer",
    "OneHotEncoder": "from sklearn.preprocessing import OneHotEncoder",
    "StandardScaler": "from sklearn.preprocessing import StandardScaler",
    "LabelEncoder": "from sklearn.preprocessing import LabelEncoder",
    "OrdinalEncoder": "from sklearn.preprocessing import OrdinalEncoder",
    "PolynomialFeatures": "from sklearn.preprocessing import PolynomialFeatures",
    "SelectKBest": "from sklearn.feature_selection import SelectKBest",
    "f_regression": "from sklearn.feature_selection import f_regression",
    "f_classif": "from sklearn.feature_selection import f_classif",
    "SVR": "from sklearn.svm import SVR",
    "SVC": "from sklearn.svm import SVC",
    "KMeans": "from sklearn.cluster import KMeans",
    "MiniBatchKMeans": "from sklearn.cluster import MiniBatchKMeans",
    "AgglomerativeClustering": "from sklearn.cluster import AgglomerativeClustering",
    "DBSCAN": "from sklearn.cluster import DBSCAN",
    "GaussianMixture": "from sklearn.mixture import GaussianMixture",
    "XGBRegressor": "from xgboost import XGBRegressor",
    "XGBClassifier": "from xgboost import XGBClassifier",
    "LGBMRegressor": "from lightgbm import LGBMRegressor",
    "LGBMClassifier": "from lightgbm import LGBMClassifier",
    "accuracy_score": "from sklearn.metrics import accuracy_score",
    "f1_score": "from sklearn.metrics import f1_score",
    "precision_score": "from sklearn.metrics import precision_score",
    "recall_score": "from sklearn.metrics import recall_score",
    "roc_auc_score": "from sklearn.metrics import roc_auc_score",
    "mean_squared_error": "from sklearn.metrics import mean_squared_error",
    "mean_absolute_error": "from sklearn.metrics import mean_absolute_error",
    "r2_score": "from sklearn.metrics import r2_score",
    "silhouette_score": "from sklearn.metrics import silhouette_score",
    "StratifiedKFold": "from sklearn.model_selection import StratifiedKFold",
    "KFold": "from sklearn.model_selection import KFold",
    "clone": "from sklearn.base import clone",
}


def _verified_import_block(task: str, installed_packages: Optional[list[str]] = None) -> str:
    """Return exact import paths for the task so the LLM never guesses sklearn modules."""
    pkgs = set(installed_packages or [])
    common = (
        "import numpy as np\n"
        "import pandas as pd\n"
        "from sklearn.compose import ColumnTransformer, make_column_selector\n"
        "from sklearn.impute import SimpleImputer\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler"
    )
    if task == "regression":
        lines = [
            common,
            "from sklearn.compose import TransformedTargetRegressor",
            "from sklearn.linear_model import Ridge, Lasso, ElasticNet",
            "from sklearn.svm import SVR",
            "from sklearn.neighbors import KNeighborsRegressor",
            "from sklearn.neural_network import MLPRegressor",
            "from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor, StackingRegressor, VotingRegressor",
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score",
        ]
        if "xgboost" in pkgs:
            lines.append("from xgboost import XGBRegressor")
        if "lightgbm" in pkgs:
            lines.append("from lightgbm import LGBMRegressor")
        return "\n".join(lines)
    if task == "clustering":
        return "\n".join([
            common,
            "from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering, DBSCAN",
            "from sklearn.mixture import GaussianMixture",
            "from sklearn.metrics import silhouette_score",
        ])
    lines = [
        common,
        "from sklearn.linear_model import LogisticRegression",
        "from sklearn.svm import SVC",
        "from sklearn.neighbors import KNeighborsClassifier",
        "from sklearn.neural_network import MLPClassifier",
        "from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, AdaBoostClassifier, StackingClassifier, VotingClassifier",
        "from sklearn.metrics import accuracy_score, f1_score",
    ]
    if "xgboost" in pkgs:
        lines.append("from xgboost import XGBClassifier")
    if "lightgbm" in pkgs:
        lines.append("from lightgbm import LGBMClassifier")
    return "\n".join(lines)


def _task_ml_strategy(meta: dict[str, Any]) -> str:
    """Return task- and package-aware algorithm, stacking, and tuning guidance."""
    task = str(meta.get("intent_task", "classification"))
    rows = int(meta.get("row_count") or 0)
    pkgs = set(meta.get("installed_packages") or [])
    extra_boosters = [p for p in ("xgboost", "lightgbm") if p in pkgs]
    extra_note = f" Also consider `{', '.join(extra_boosters)}` if helpful." if extra_boosters else ""

    if task == "regression":
        small_note = " `SVR(C=10.0)` / `KNN`," if 0 < rows <= 8000 else ""
        return (
            f"Candidate families: regularized linear (`Ridge`, `ElasticNet`),{small_note} bagging trees (`RandomForestRegressor`, `ExtraTreesRegressor`, `n_jobs=2`), "
            f"and boosting (`HistGradientBoostingRegressor`, `GradientBoostingRegressor`).{extra_note} "
            "If `y_train > 0` and skewed, compare `TransformedTargetRegressor(regressor=..., func=np.log1p, inverse_func=np.expm1)`. "
            "Test a `StackingRegressor` (e.g. Ridge + RandomForest + HistGradientBoosting with `final_estimator=Ridge()`, `cv=3`) or `VotingRegressor` ensemble.\n"
            "Hyperparameter playbook: overfitting (`train_score >> val r2`) -> lower `max_depth`, raise `min_samples_leaf`/`alpha`/`l2_regularization`, or stack diverse models; "
            "underfitting (both train & val low) -> raise `n_estimators`/`max_depth`/`max_iter`, lower `alpha`/`learning_rate` (with more trees), and add interaction/ratio/log1p features."
        )
    if task == "clustering":
        return (
            "Candidate families: `KMeans`, `MiniBatchKMeans`, `GaussianMixture`, `AgglomerativeClustering` across multiple `n_clusters` (e.g. `2..7`) and `init`/`covariance_type` settings; "
            "select the pipeline with the highest `silhouette_score` on `val_df`."
        )
    small_note = " `SVC(probability=True, C=...)` / `MLPClassifier`," if 0 < rows <= 8000 else ""
    imb_note = " (dataset is imbalanced: test `class_weight='balanced'` on LogisticRegression/RandomForestClassifier/ExtraTreesClassifier/HistGradientBoostingClassifier only — NOT GradientBoostingClassifier or MLPClassifier)" if float(meta.get("class_imbalance_ratio") or 1.0) > 2.0 else ""
    return (
        f"Candidate families: linear (`LogisticRegression(max_iter=1000)`),{small_note} bagging trees (`RandomForestClassifier`, `ExtraTreesClassifier`, `n_jobs=2`), "
        f"and boosting (`HistGradientBoostingClassifier`, `GradientBoostingClassifier`).{extra_note}{imb_note} "
        "Test a `StackingClassifier` (e.g. LogisticRegression + RandomForest + HistGradientBoosting with `final_estimator=LogisticRegression()`, `cv=3`) or `VotingClassifier(voting='soft')` ensemble.\n"
        "Hyperparameter playbook: overfitting (`train_score >> val f1/accuracy`) -> lower `C`/`max_depth`, raise `min_samples_leaf`/`l2_regularization`, or stack linear+tree+boosting models; "
        "underfitting (both train & val low) -> raise `C`/`n_estimators`/`max_depth`/`max_iter`, lower `l2_regularization`, tune `learning_rate`, and add domain ratio/interaction features."
    )


def _build_contract_prompt(fact_json: str, meta: dict[str, Any]) -> str:
    task = meta.get("intent_task", "classification")
    num_cols = meta.get("numeric_columns") or []
    cat_cols = meta.get("categorical_columns") or []
    strategy = _task_ml_strategy(meta)
    imports = _verified_import_block(str(task), meta.get("installed_packages"))
    return (
        f"Data & Environment Fact Sheet:\n{fact_json}\n\n"
        f"Task Type: `{task}`\n"
        f"NUM_COLS = {json.dumps(num_cols)}\n"
        f"CAT_COLS = {json.dumps(cat_cols)}\n\n"
        f"Verified Imports (use these exact module paths — never guess `import HistGradientBoostingRegressor` etc.):\n```python\n{imports}\n```\n\n"
        "Output ONLY ONE ```python``` code block defining `build_and_train(train_df, val_df, feature_cols, target_col)` with NO prose or explanations outside the code block.\n\n"
        "Strict Rules (follow every rule carefully):\n"
        "1. File I/O, paths, `pickle`, `metrics.json`, and FastAPI serving are handled automatically by the caller — "
        "do NOT read CSV files, do NOT write files, and do NOT use `os.environ` or `argparse`.\n"
        "2. Return `(best_pipe, best_metrics)`:\n"
        "   - Build a **fresh** `pipe = Pipeline([('fe', FunctionTransformer(engineer_features, validate=False)), ('prep', prep), ('model', est)])` inside your candidate loop for each `(name, est)`, "
        "wrap each candidate fit/eval in `try: ... except Exception as exc: print(f'[candidate] {name}: skipped ({exc})'); continue` so one estimator issue (e.g. `XGBClassifier` on string classes) never aborts the rest, "
        "NEVER mutate `pipe.named_steps[...] = ...`, NEVER call `cross_val_score(est, X_train, ...)` on raw un-encoded `X_train`, and NEVER call `prep.fit_transform()` outside `Pipeline`!\n"
        "   - `best_pipe` MUST be the fitted `Pipeline` object (NEVER assign `best_pipe` to the string `name`, and verify every variable name matches); it must accept raw `pd.DataFrame` `train_df[feature_cols]` / `val_df[feature_cols]` directly via `.fit(...)` and `.predict(...)`.\n"
        "   - For classification, keep `y_train = train_df[target_col]` / `y_val = val_df[target_col]` as-is — NEVER call `pd.to_numeric(..., errors='coerce')` on string class targets.\n"
        "   - Always encode categoricals with `Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=30))])`.\n"
        "3. **Mandatory Named-Column Feature Engineering:** Implement a top-level `engineer_features(df)` function wrapped in "
        "`FunctionTransformer(engineer_features, validate=False)` as step 1 of `Pipeline` — NEVER return `df.copy()` unchanged, NEVER use arbitrary index math like `num_c[0] / num_c[1]`, and ALWAYS use `.fillna(0.0)` (NEVER `.combine_first(0.0)` — scalar raises `AttributeError`)! "
        "Instead, pick real column names from `NUM_COLS`/`CAT_COLS` and engineer 4+ domain features guarded with `if {'colA', 'colB'}.issubset(out.columns):` "
        "(e.g., totals/sums across related columns, differences/gaps between paired columns, sub-score averages, safe ratios `a / (abs(b) + 1.0)` using `abs(...)` so negative values never zero out, `np.log1p(np.clip(x, 0, None))`, or datetime parts) "
        "and select columns inside `ColumnTransformer` via `make_column_selector(dtype_include=np.number)` and `make_column_selector(dtype_exclude=np.number)` so `predict(raw_df)` matches identically at inference time!\n"
        f"4. **Multi-Algorithm Comparison, Stacking & Hyperparameter Tuning:** Do NOT rely on a single default estimator. Benchmark 3+ diverse candidates/configs on `val_df`, print each via `print(f'[candidate] {{name}}: val={{val_s:.4f}} train={{tr_s:.4f}}')`, and pick the best:\n{strategy}\n"
        "5. `best_metrics` MUST include Python `float` validation metrics (`{'rmse', 'mae', 'r2'}` for regression; `{'accuracy', 'f1'}` for classification; `{'silhouette_score'}` for clustering) "
        "plus `'train_score'` (train primary score) and `'winner_model'` (string name) so subsequent iterations can diagnose overfitting vs underfitting."
    )


def _write_train_harness(
    train_path: Path,
    artifacts_dir: Path,
    metrics_path: Path,
    meta: dict[str, Any],
) -> None:
    """Write deterministic data-loading, training, evaluation, and saving runner."""
    dp = meta.get("data_paths") or {}
    train_csv = dp.get("train_path") or dp.get("raw_path") or ""
    val_csv = dp.get("val_path") or dp.get("raw_path") or ""
    test_csv = dp.get("test_path") or ""
    target_col = meta.get("target_column")
    feat_cols = meta.get("feature_columns") or []
    drop_cols = meta.get("drop_columns") or []
    task_type = meta.get("intent_task") or "classification"
    art_json = json.dumps(artifacts_dir.as_posix())
    met_json = json.dumps(metrics_path.as_posix())

    code = f'''"""Auto-generated deterministic training runner invoking `custom_model.build_and_train`."""
import inspect
import ast
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACTS_DIR = Path({art_json})
METRICS_PATH = Path({met_json})
TRAIN_PATH = {json.dumps(train_csv)}
VAL_PATH = {json.dumps(val_csv)}
TEST_PATH = {json.dumps(test_csv)}
TARGET_COL = {json.dumps(target_col)}
FEATURE_COLS = {json.dumps(feat_cols)}
DROP_COLS = {json.dumps(drop_cols)}
TASK_TYPE = {json.dumps(task_type)}

sys.path.insert(0, str(ARTIFACTS_DIR))
import custom_model  # noqa: E402


def _load_df(path_str: str) -> pd.DataFrame:
    if path_str and Path(path_str).exists():
        df = pd.read_csv(path_str)
        return df.drop(columns=[c for c in DROP_COLS if c != TARGET_COL], errors="ignore")
    return pd.DataFrame()


def _fallback_metrics(model, val_df: pd.DataFrame) -> dict:
    if val_df.empty or not FEATURE_COLS:
        return {{"status": "trained"}}
    X_val = val_df[[c for c in FEATURE_COLS if c in val_df.columns]]
    y_pred = model.predict(X_val)
    if not TARGET_COL or TARGET_COL not in val_df.columns:
        return {{"samples_scored": int(len(y_pred))}}
    y_true = val_df[TARGET_COL]
    if TASK_TYPE == "regression":
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        return {{
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }}
    from sklearn.metrics import accuracy_score, f1_score
    return {{
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }}


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = _load_df(TRAIN_PATH)
    val_df = _load_df(VAL_PATH)
    if val_df.empty:
        val_df = train_df

    feats = [c for c in FEATURE_COLS if c in train_df.columns] if not train_df.empty else list(FEATURE_COLS)
    sig = inspect.signature(custom_model.build_and_train)
    args = [train_df, val_df, feats, TARGET_COL]
    if len(sig.parameters) >= 5:
        args.append(TASK_TYPE)
    out = custom_model.build_and_train(*args[:len(sig.parameters)])

    if isinstance(out, dict):
        model = out["model"]
        metrics = dict(out.get("metrics") or {{}})
    elif isinstance(out, tuple) and len(out) == 2:
        model, metrics = out
        metrics = dict(metrics or {{}})
    else:
        model, metrics = out, {{}}

    if not metrics:
        metrics = _fallback_metrics(model, val_df)

    # Verify model works directly on validation DataFrame (catches fit/predict mismatch early)
    eval_df = _load_df(TEST_PATH) if TEST_PATH and Path(TEST_PATH).exists() else val_df
    try:
        base_m = getattr(model, "regressor_", model)
        if hasattr(base_m, "named_steps") and "fe" in base_m.named_steps and not train_df.empty:
            fe_out = base_m.named_steps["fe"].transform(train_df[feats].head(2))
            if hasattr(fe_out, "columns"):
                added_cols = [str(c) for c in fe_out.columns if c not in feats]
                print(f"[fe_cols] engineered {{len(added_cols)}} features: {{added_cols[:12]}}")
    except Exception:
        pass
    if not eval_df.empty and feats and TARGET_COL and TARGET_COL in eval_df.columns:
        try:
            test_m = _fallback_metrics(model, eval_df)
            for k, v in test_m.items():
                metrics.setdefault(k, v)
        except Exception:
            # Re-raise so self-repair catches any pipeline mismatch on raw val/test DataFrames
            raise

    clean_metrics = {{}}
    for k, v in metrics.items():
        try:
            fv = float(v)
            clean_metrics[k] = 0.0 if (math.isnan(fv) or math.isinf(fv)) else round(fv, 4)
        except (TypeError, ValueError):
            clean_metrics[k] = v

    with open(ARTIFACTS_DIR / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    METRICS_PATH.write_text(json.dumps(clean_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''
    train_path.write_text(code, encoding="utf-8")


def _write_infer_wrapper(infer_path: Path, meta: dict[str, Any]) -> None:
    """Write deterministic inference wrapper loading model.pkl beside custom_model.py."""
    feat_cols = meta.get("feature_columns") or []
    col_types = meta.get("columns") or {}
    code = f'''"""Auto-generated deterministic inference wrapper for Autonomous Code-Gen."""
import importlib.util
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

FEATURE_COLS = {json.dumps(feat_cols)}
COL_TYPES = {json.dumps({c: col_types.get(c, "categorical") for c in feat_cols})}
_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        cm_path = BASE / "custom_model.py"
        if cm_path.exists():
            spec = importlib.util.spec_from_file_location("custom_model", str(cm_path))
            cm_mod = importlib.util.module_from_spec(spec)
            sys.modules["custom_model"] = cm_mod
            spec.loader.exec_module(cm_mod)
        with open(BASE / "model.pkl", "rb") as fh:
            _MODEL = pickle.load(fh)
    return _MODEL


def _coerce_row(payload: dict[str, Any]) -> dict[str, Any]:
    raw = payload.get("features", payload) if isinstance(payload, dict) else {{}}
    if not isinstance(raw, dict):
        raw = {{}}
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if isinstance(prompt, str) and prompt.strip():
        try:
            parsed = json.loads(prompt)
            if isinstance(parsed, dict):
                raw = {{**raw, **parsed}}
        except Exception:
            for k, v in re.findall(r"([A-Za-z0-9_%()]+)\\s*[:=]\\s*([^,;\\n]+)", prompt):
                raw.setdefault(k, v.strip())

    row: dict[str, Any] = {{}}
    for col in FEATURE_COLS:
        val = raw.get(col)
        if val is None:
            row[col] = 0.0 if COL_TYPES.get(col) == "numeric" else "unknown"
        elif COL_TYPES.get(col) == "numeric":
            try:
                row[col] = float(val)
            except (TypeError, ValueError):
                row[col] = 0.0
        else:
            row[col] = str(val)
    return row


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    model = _get_model()
    if FEATURE_COLS:
        df = pd.DataFrame([_coerce_row(payload or {{}})])[FEATURE_COLS]
        pred = model.predict(df)
    else:
        pred = model.predict([payload or {{}}])
    val = pred[0].item() if hasattr(pred[0], "item") else pred[0]
    out: dict[str, Any] = {{"prediction": val}}
    if FEATURE_COLS and hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(df)[0]
            classes = getattr(model, "classes_", None)
            if classes is not None:
                out["probabilities"] = {{str(c): round(float(p), 4) for c, p in zip(classes, probs)}}
        except Exception:
            pass
    return out
'''
    infer_path.write_text(code, encoding="utf-8")


def _trim_traceback(err_txt: str, limit: int = 1800) -> str:
    if len(err_txt) <= limit:
        return err_txt
    head = err_txt[:700].rstrip()
    tail = err_txt[-(limit - 750):].lstrip()
    return f"{head}\n... [middle frames omitted] ...\n{tail}"


def _run_smoke_test(infer_path: Path, sample_payload: dict[str, Any], cwd: Path) -> tuple[bool, Any]:
    """Import infer_custom.py in a clean subprocess and verify predict(sample_payload) works."""
    code = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('infer_custom', r'{infer_path}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"out = mod.predict({json.dumps(sample_payload)})\n"
        "assert isinstance(out, dict), f'predict must return dict, got {type(out)}'\n"
        "print(json.dumps(out, default=str))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "unknown smoke test error").strip()
        return False, _trim_traceback(err, 1500)
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        return True, parsed
    except Exception as exc:  # noqa: BLE001
        return False, f"Invalid JSON output from infer_custom.predict: {exc} | stdout={proc.stdout[-400:]}"


def _sanitize_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            clean[k] = 0.0
        elif isinstance(v, dict):
            clean[k] = _sanitize_metrics(v)
        else:
            clean[k] = v
    return clean


def _find_missing_known_imports(code: str) -> list[str]:
    """Scan `code` with AST to list all undefined symbols present in `_SKLEARN_IMPORTS` (plus np/pd)."""
    if not code:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    defined: set[str] = set()
    used: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                    defined.add(a.arg)
                if node.args.vararg:
                    defined.add(node.args.vararg.arg)
                if node.args.kwarg:
                    defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node.ctx, ast.Load) and node.id not in used:
                used.append(node.id)
    extra_known = {"np": "import numpy as np", "pd": "import pandas as pd", **_SKLEARN_IMPORTS}
    return [extra_known[sym] for sym in used if sym not in defined and sym in extra_known]


def _inject_missing_known_imports(code: str) -> tuple[str, list[str]]:
    """Prepend missing known sklearn/numpy/pandas imports safely after docstrings/__future__."""
    missing = _find_missing_known_imports(code)
    if not missing:
        return code, []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    insert_idx = 0
    for stmt in tree.body:
        is_docstring = (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        is_future = isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
        if is_docstring or is_future:
            insert_idx = max(insert_idx, int(stmt.end_lineno or 0))
        else:
            break
    lines = code.splitlines()
    patched = lines[:insert_idx] + missing + lines[insert_idx:]
    trailing_nl = "\n" if code.endswith("\n") else ""
    return "\n".join(patched) + trailing_nl, missing


def _error_signature(err: str) -> str:
    """Normalize a traceback/error string so repeated identical errors match across runs."""
    if not err:
        return ""
    lines = [ln.strip() for ln in err.strip().splitlines() if ln.strip()]
    core = ""
    for ln in reversed(lines):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)\b", ln):
            core = ln
            break
    if not core:
        core = lines[-1] if lines else err.strip()
    core = re.sub(r'File "[^"]+"', 'File "<path>"', core)
    core = re.sub(r"\bline \d+\b", "line N", core)
    return re.sub(r"\s+", " ", core).strip().lower()


def _diag_hint(err: str, code: str = "", task_type: str = "") -> str:
    hints = []
    missing_all = _find_missing_known_imports(code) if code else []
    if missing_all:
        hints.append(
            "- Root cause hint: ALL missing imports detected in `custom_model.py` — add ALL of these at the top right now:\n  "
            + "\n  ".join(missing_all)
        )
    else:
        for pat in (
            r"NameError: name '([A-Za-z0-9_]+)' is not defined",
            r"ModuleNotFoundError: No module named '([A-Za-z0-9_]+)'",
        ):
            m = re.search(pat, err)
            if m:
                sym = m.group(1)
                if sym in _SKLEARN_IMPORTS:
                    hints.append(f"- Root cause hint: use exact import `{_SKLEARN_IMPORTS[sym]}` (never `import {sym}`).")
                elif "ModuleNotFoundError" not in pat:
                    hints.append(f"- Root cause hint: `{sym}` is not defined — add its proper `from ... import {sym}` (or `import {sym}`) at top of `custom_model.py`.")
    if "named_steps" in err or "does not support item assignment" in err:
        hints.append("- Root cause hint: never assign `pipe.named_steps['model'] = ...`; build a fresh `pipe = Pipeline([('fe', FunctionTransformer(engineer_features, validate=False)), ('prep', prep), ('model', est)])` inside your loop for each candidate.")
    if "Specifying the columns using strings is only supported for dataframes" in err:
        hints.append("- Root cause hint: you called `prep.fit_transform()` before passing into `Pipeline`, turning the DataFrame into a NumPy array! Pass the raw DataFrame directly into `pipe = Pipeline([('prep', prep), ('model', model)]); pipe.fit(train_df[feature_cols], train_df[target_col])`.")
    if "median strategy with non-numeric data" in err:
        hints.append("- Root cause hint: use `make_column_selector(dtype_include=np.number)` and `make_column_selector(dtype_exclude=np.number)` (or `NUM_COLS` and `CAT_COLS`), never numeric `SimpleImputer(strategy='median')` on string columns.")
    elif "could not convert string to float" in err:
        hints.append("- Root cause hint: raw categorical strings reached a numeric estimator — always wrap `prep` inside `Pipeline` and pass the full `Pipeline` (never bare `est` on raw `X_train` in `cross_val_score` or `.fit`).")
    if "sklearn.imputer" in err:
        hints.append("- Root cause hint: use `from sklearn.impute import SimpleImputer` (not `sklearn.imputer`).")
    if "unexpected keyword argument 'subsample'" in err and "HistGradientBoosting" in err:
        hints.append("- Root cause hint: `HistGradientBoostingClassifier`/`HistGradientBoostingRegressor` does NOT accept `subsample` — remove `subsample=...` (use `max_iter`, `learning_rate`, `max_depth`, `min_samples_leaf`, `l2_regularization`).")
    if "unexpected keyword argument 'class_weight'" in err:
        hints.append("- Root cause hint: `GradientBoostingClassifier`, `AdaBoostClassifier`, `KNeighborsClassifier`, `MLPClassifier`, and `XGBClassifier` do NOT accept `class_weight` — remove `class_weight=...` from that estimator (only `LogisticRegression`, `RandomForestClassifier`, `ExtraTreesClassifier`, `SVC`, and `HistGradientBoostingClassifier` accept `class_weight`).")
    if "Invalid classes inferred from unique values of y" in err:
        hints.append("- Root cause hint: `XGBClassifier` requires integer target classes `[0..K-1]`, not strings — wrap each candidate fit in `try: ... except Exception as exc: print(f'[candidate] {name}: skipped ({exc})'); continue` or remove `XGBClassifier`.")
    if "features as input" in err or ("expecting" in err and "features" in err):
        hints.append("- Root cause hint: fit ONE `Pipeline` on `train_df[feature_cols]` only, and call `pipe.predict(val_df[feature_cols])` — never call `fit_transform()` separately on `val_df`.")
    if "'float' object has no attribute 'dtype'" in err or "combine_first(" in code:
        hints.append("- Root cause hint: `Series.combine_first(0.0)` crashes pandas because `0.0` is a scalar float — replace every `.combine_first(...)` scalar call with `.fillna(0.0)` inside `engineer_features(df)`.")
    if "All candidate estimators failed" in err:
        hints.append("- Root cause hint: every candidate estimator inside your loop failed — inspect the candidate errors above, use `.fillna(0.0)` instead of `.combine_first(0.0)` in `engineer_features`, preserve raw target labels for classification, and make sure `best_pipe` is the fitted `Pipeline` (not the candidate `name` string).")
    if task_type == "classification" and "pd.to_numeric" in code and "target_col" in code:
        hints.append("- Root cause hint: NEVER call `pd.to_numeric(train_df[target_col], ...)` on classification targets — it turns string labels (e.g. 'Dropout'/'Graduate') into `0.0`! Keep `y_train = train_df[target_col]` and `y_val = val_df[target_col]` unchanged.")
    if "'str' object has no attribute 'predict'" in err or ("'str' object" in err and "best_pipe" in code):
        hints.append("- Root cause hint: `best_pipe` was assigned or unpacked as a `str` (`name`) instead of the fitted `Pipeline` object — verify tuple unpacking order and return `(best_pipe, best_metrics)`.")
    if "SyntaxError" in err and any(k in err for k in ("was never closed", "unterminated", "unexpected EOF", "EOF while scanning")):
        hints.append("- Root cause hint: your previous script was truncated mid-statement because the file was too long! Write a concise `custom_model.py` (under ~90 lines, NO prose before/after the code block, compact candidate definitions) and ensure every bracket/dict/function closes cleanly with `return best_pipe, best_metrics`.")
    return ("\n" + "\n".join(hints)) if hints else ""


def _build_repair_prompt(
    effective_prompt: str,
    task_type: str,
    meta: dict[str, Any],
    code: str,
    last_error: str,
) -> str:
    """Build a traceback self-repair prompt enriched with AST/API diagnostic hints."""
    return (
        f"REPAIR TASK\n"
        f"Task Goal: {effective_prompt}\n"
        f"Task Type: `{task_type}`\n"
        f"NUM_COLS = {json.dumps(meta.get('numeric_columns') or [])}\n"
        f"CAT_COLS = {json.dumps(meta.get('categorical_columns') or [])}\n\n"
        f"Failing `custom_model.py`:\n```python\n{code or '# missing'}\n```\n\n"
        f"Execution Traceback:\n{last_error}{_diag_hint(last_error, code or '', task_type=task_type)}\n\n"
        "Diagnose the root cause and output ONLY ONE corrected ```python``` block for the entire `custom_model.py` "
        "file defining `def build_and_train(train_df, val_df, feature_cols, target_col):` and returning `(fitted_pipeline, metrics_dict)`."
    )


def _metric_score(metrics: dict[str, Any], task_type: str) -> tuple[float, ...]:
    """Return a comparable higher-is-better score tuple from validation metrics."""
    if task_type == "regression":
        if "r2" in metrics and "rmse" in metrics:
            return (float(metrics["r2"]), -float(metrics["rmse"]))
        if "r2" in metrics:
            return (float(metrics["r2"]),)
        if "rmse" in metrics:
            return (-float(metrics["rmse"]),)
        if "mae" in metrics:
            return (-float(metrics["mae"]),)
        return (-1e9,)
    if task_type == "clustering":
        return (float(metrics.get("silhouette_score", -1e9)),)
    if "f1" in metrics or "accuracy" in metrics:
        primary = float(metrics.get("f1", metrics.get("accuracy", -1e9)))
        secondary = float(metrics.get("accuracy", primary))
        return (primary, secondary)
    return (-1e9,)


def _is_near_ceiling(metrics: dict[str, Any], task_type: str) -> bool:
    """Return True when validation score is already near 1.0 so extra rounds aren't needed."""
    if task_type == "regression":
        return "r2" in metrics and float(metrics["r2"]) >= 0.995
    if task_type == "clustering":
        return "silhouette_score" in metrics and float(metrics["silhouette_score"]) >= 0.95
    key = "f1" if "f1" in metrics else ("accuracy" if "accuracy" in metrics else "")
    return bool(key) and float(metrics[key]) >= 0.995


def _inspect_model_code(code: str) -> dict[str, list[str]]:
    """Extract called ML model names and engineered feature column names via AST."""
    models: list[str] = []
    features: list[str] = []
    if not code:
        return {"models": models, "features": features}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"models": models, "features": features}
    skip_calls = {"Pipeline", "ColumnTransformer", "SimpleImputer", "StandardScaler", "OneHotEncoder", "FunctionTransformer", "make_column_selector"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name and name not in skip_calls and (
                name in _SKLEARN_IMPORTS or name.endswith(("Regressor", "Classifier", "Boosting", "Forest", "KMeans", "Mixture", "Clustering"))
            ):
                if name not in models:
                    models.append(name)
        elif isinstance(node, ast.FunctionDef) and node.name == "engineer_features":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if (
                            isinstance(tgt, ast.Subscript)
                            and isinstance(tgt.slice, ast.Constant)
                            and isinstance(tgt.slice.value, str)
                            and tgt.slice.value not in features
                        ):
                            features.append(tgt.slice.value)
    return {"models": models, "features": features}


def _execute_and_verify(
    custom_code: str,
    custom_path: Path,
    train_path: Path,
    infer_path: Path,
    metrics_path: Path,
    job_dir: Path,
    artifacts_dir: Path,
    sample_payload: dict[str, Any],
    run_label: str,
    log=print,
) -> tuple[bool, dict[str, Any], dict[str, Any], float, str]:
    """Compile `custom_code`, run `train_custom.py`, validate `metrics.json`, and smoke-test inference."""
    if not custom_code or "def build_and_train" not in custom_code:
        return False, {}, {}, 0.0, "Model did not define `def build_and_train(train_df, val_df, feature_cols, target_col):`."

    custom_code, injected_imports = _inject_missing_known_imports(custom_code)
    if injected_imports:
        log(f"[codegen][{run_label}] auto-injected {len(injected_imports)} missing import(s): {', '.join(injected_imports)}")

    custom_path.write_text(custom_code, encoding="utf-8")

    try:
        py_compile.compile(str(custom_path), doraise=True)
    except py_compile.PyCompileError as exc:
        return False, {}, {}, 0.0, f"SyntaxError in custom_model.py: {exc}"

    if metrics_path.exists():
        metrics_path.unlink()
    log(f"[codegen][{run_label}] executing train_custom.py...")
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(train_path)],
            cwd=str(job_dir),
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return False, {}, {}, round(time.time() - t0, 2), "TimeoutExpired: training exceeded 300s limit."

    elapsed = round(time.time() - t0, 2)
    if proc.stdout:
        noisy_prefixes = ("[LightGBM]", "You can set `force_row_wise", "And if memory is not enough", "No further splits with positive gain")
        clean_lines = [
            ln.strip() for ln in proc.stdout.splitlines()
            if ln.strip() and not ln.strip().startswith(noisy_prefixes)
        ]
        for line in clean_lines[-30:]:
            log(f"[codegen][{run_label}] {line}")
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout or "non-zero exit").strip()
        if proc.stderr and proc.stdout:
            cand_lines = [
                ln.strip() for ln in proc.stdout.splitlines()
                if "[candidate]" in ln and any(k in ln.lower() for k in ("skipped", "fail", "error"))
            ]
            if cand_lines:
                err_txt = "Candidate errors from stdout:\n" + "\n".join(cand_lines[:4]) + "\n\n" + err_txt
        return False, {}, {}, elapsed, _trim_traceback(err_txt, 1800)

    try:
        metrics = _sanitize_metrics(json.loads(metrics_path.read_text(encoding="utf-8")))
        assert isinstance(metrics, dict) and len(metrics) > 0
    except Exception as exc:  # noqa: BLE001
        return False, {}, {}, elapsed, f"ContractError: invalid metrics.json ({exc})."

    ok_smoke, smoke_out = _run_smoke_test(infer_path, sample_payload, cwd=artifacts_dir)
    if not ok_smoke:
        return False, {}, {}, elapsed, f"InferenceSmokeTestFailed:\n{smoke_out}"

    return True, metrics, smoke_out, elapsed, ""


def _build_optimize_prompt(
    effective_prompt: str,
    meta: dict[str, Any],
    best_code: str,
    best_metrics: dict[str, Any],
    round_idx: int,
    total_rounds: int,
    prev_error: str = "",
) -> str:
    """Build an iterative optimization prompt to push validation accuracy/R2 higher."""
    task = str(meta.get("intent_task", "classification"))
    num_cols = meta.get("numeric_columns") or []
    cat_cols = meta.get("categorical_columns") or []
    strategy = _task_ml_strategy(meta)
    if round_idx == 1:
        focus = (
            "1. Replace any positional `num_c[0]`/`num_c[1]` index tricks in `engineer_features(df)` with 5+ **named domain features** "
            "using actual column names from `NUM_COLS` (e.g. totals/sums, year/age gaps, service means, safe ratios, `np.log1p` on skewed non-negative numerics) guarded by `if {'c1','c2'}.issubset(out.columns):`.\n"
            "2. Sweep **new tuned hyperparameter configs** (e.g., `learning_rate` in `[0.03, 0.05]` + `subsample=0.8` + `max_depth` in `[3, 4, 5]`, `min_samples_leaf=3`, or `C`/`alpha` sweep) "
            + ("and test `TransformedTargetRegressor` wrapping boosting/forest models (`GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `RandomForestRegressor`) if target > 0."
               if task == "regression"
               else "and test regularized linear + boosted + forest variants with tuned depth/leaf/class weights.")
        )
    else:
        focus = (
            "1. Do NOT echo the exact same winning model config unchanged! Refine/prune engineered features and tune `l2_regularization`, `min_samples_leaf`, `max_depth`, and `learning_rate` based on `train_score` vs validation score.\n"
            "2. Build and benchmark a **`StackingRegressor` / `StackingClassifier`** (`cv=3`, combining top 3 diverse model families such as Ridge/LogisticRegression + RandomForest/ExtraTrees + HistGradientBoosting/GradientBoosting) "
            "and a **`VotingRegressor` / `VotingClassifier`** ensemble."
        )
    err_note = (
        f"\nAvoid this mistake from the previous attempt:\n{prev_error[-500:]}{_diag_hint(prev_error, best_code, task_type=task)}\n"
        if prev_error
        else ""
    )
    return (
        f"OPTIMIZATION ITERATION {round_idx}/{total_rounds}\n"
        f"Task Goal: {effective_prompt}\n"
        f"Task Type: `{task}` | Rows: {meta.get('row_count', 0)} | Missing %: {meta.get('missing_value_pct', 0.0)} | Imbalance: {meta.get('class_imbalance_ratio', 1.0)}\n"
        f"Current Best Validation Metrics: {json.dumps(best_metrics)}\n"
        f"Target Sample Values: {json.dumps(meta.get('target_sample_values') or [])}\n"
        f"NUM_COLS = {json.dumps(num_cols)}\n"
        f"CAT_COLS = {json.dumps(cat_cols)}\n\n"
        f"Verified Imports:\n```python\n{_verified_import_block(task, meta.get('installed_packages'))}\n```\n\n"
        f"Current Working `custom_model.py`:\n```python\n{best_code}\n```\n"
        f"{err_note}\n"
        f"Task-Aware Strategy & Tuning Guide:\n{strategy}\n\n"
        f"Your objective is to BEAT `{best_metrics}` cleanly:\n{focus}\n"
        "Print every candidate via `print(f'[candidate] {name}: val={val_s:.4f} train={tr_s:.4f}')` inside your loop, "
        "wrap each candidate fit/eval in `try: ... except Exception as exc: print(f'[candidate] {name}: skipped ({exc})'); continue`, "
        "build a fresh `Pipeline` inside the loop per candidate (never mutate `pipe.named_steps` or call `cross_val_score` on raw `X_train`), "
        "use `.fillna(0.0)` instead of `.combine_first(0.0)`, NEVER call `pd.to_numeric` on classification `target_col`, store the fitted `Pipeline` as `best_pipe` (not `name`), "
        "keep `OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=30)` and `n_jobs=2`, "
        "use `make_column_selector`, include `'train_score'` and `'winner_model'` in `best_metrics`, "
        "and output ONLY ONE complete ```python``` block defining `engineer_features(df)` and `build_and_train(train_df, val_df, feature_cols, target_col)` returning `(best_pipe, best_metrics)`."
    )


def run(
    job_dir: Path,
    profile,
    intent,
    hardware,
    prompt: str = "",
    max_attempts: int = 6,
    improve_rounds: Optional[int] = None,
    log=print,
) -> CodeGenResult:
    """Execute autonomous code-gen + traceback self-repair + iterative optimization."""
    from app.core.config import test_mode

    if improve_rounds is None:
        improve_rounds = 0 if test_mode() else max(0, int(os.environ.get("AUTOMODEL_CODEGEN_ITERS", "2")))

    job_dir = Path(job_dir)
    artifacts_dir = job_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    result = CodeGenResult(artifacts_dir=str(artifacts_dir))

    if not ollama_client.is_ollama_available():
        raise RuntimeError(
            f"Ollama model '{ollama_client.OLLAMA_MODEL}' is not reachable at {ollama_client.OLLAMA_URL}. "
            "Start Ollama (`ollama serve`) to run Autonomous Code-Gen."
        )

    effective_prompt = prompt or f"Build the best model for {getattr(intent, 'domain', 'general')} ({getattr(intent, 'task_type', 'ml')})."
    fact_json, sample_payload, meta = _build_fact_sheet(effective_prompt, profile, intent, hardware)
    result.sample_payload = sample_payload
    task_type = str(meta.get("intent_task", "classification"))

    custom_path = artifacts_dir / "custom_model.py"
    train_path = job_dir / "train_custom.py"
    infer_path = artifacts_dir / "infer_custom.py"
    metrics_path = artifacts_dir / "metrics.json"
    model_pkl_path = artifacts_dir / "model.pkl"

    _write_train_harness(train_path, artifacts_dir, metrics_path, meta)
    _write_infer_wrapper(infer_path, meta)

    log(f"[codegen] generating `build_and_train(...)` with {ollama_client.OLLAMA_MODEL}...")
    raw_reply = ollama_client.chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_contract_prompt(fact_json, meta)},
        ],
        temperature=0.2,
        num_predict=_CODEGEN_MAX_TOKENS,
        timeout=600,
    )
    if not raw_reply:
        raise RuntimeError(
            ollama_client.get_last_error() or f"{ollama_client.OLLAMA_MODEL} returned an empty response."
        )

    blocks = ollama_client.extract_python_blocks(raw_reply)
    custom_code = next((b for b in blocks if "def build_and_train" in b), blocks[0] if blocks else None)

    last_error = ""
    prev_err_sig = ""
    same_error_count = 0
    safety_cap = max(max_attempts * 3, 15)
    best_code: Optional[str] = None
    best_metrics: dict[str, Any] = {}
    best_smoke: dict[str, Any] = {}
    best_model_bytes: Optional[bytes] = None
    best_train_seconds = 0.0
    best_attempt = 0

    for attempt in range(1, safety_cap + 1):
        result.attempts = attempt
        if attempt > 1:
            result.repaired = True
            temp = min(0.5, 0.2 + 0.08 * max(0, same_error_count - 1))
            log(
                f"[codegen][repair step {attempt} | repeat {same_error_count}/{max_attempts}] "
                f"feeding error back to {ollama_client.OLLAMA_MODEL}..."
            )
            repair_prompt = _build_repair_prompt(
                effective_prompt, task_type, meta, custom_code or "", last_error
            )
            repaired_reply = ollama_client.chat(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": repair_prompt}],
                temperature=temp,
                num_predict=_CODEGEN_MAX_TOKENS,
                timeout=600,
            )
            if not repaired_reply:
                last_error = ollama_client.get_last_error() or "Repair call returned empty response."
                err_sig = _error_signature(last_error)
                same_error_count = (same_error_count + 1) if err_sig == prev_err_sig else 1
                prev_err_sig = err_sig
                log(f"[codegen][repair step {attempt} | repeat {same_error_count}/{max_attempts}] {last_error}")
                result.repair_history.append({"attempt": attempt, "error": last_error, "repeat": same_error_count})
                if same_error_count >= max_attempts:
                    break
                continue
            rblocks = ollama_client.extract_python_blocks(repaired_reply)
            cand = next((b for b in rblocks if "def build_and_train" in b), rblocks[0] if rblocks else None)
            if cand:
                custom_code = cand

        ok, cand_metrics, cand_smoke, elapsed, err_msg = _execute_and_verify(
            custom_code or "",
            custom_path,
            train_path,
            infer_path,
            metrics_path,
            job_dir,
            artifacts_dir,
            sample_payload,
            run_label=f"attempt {attempt}",
            log=log,
        )
        if not ok:
            last_error = err_msg
            err_sig = _error_signature(last_error)
            same_error_count = (same_error_count + 1) if err_sig == prev_err_sig else 1
            prev_err_sig = err_sig
            log(f"[codegen][attempt {attempt} | repeat {same_error_count}/{max_attempts}] {last_error[-400:]}")
            result.repair_history.append({"attempt": attempt, "error": last_error, "repeat": same_error_count})
            if same_error_count >= max_attempts:
                break
            continue

        best_code = custom_path.read_text(encoding="utf-8") if custom_path.exists() else custom_code
        best_metrics = cand_metrics
        best_smoke = cand_smoke
        best_train_seconds = elapsed
        best_attempt = attempt
        best_model_bytes = model_pkl_path.read_bytes() if model_pkl_path.exists() else None
        break

    if best_code is None:
        raise RuntimeError(
            f"Autonomous Code-Gen failed after {same_error_count} repeated attempts (step {result.attempts}). "
            f"Last error:\n{last_error}"
        )

    # Iterative optimization rounds after initial working solution
    iters_dir = job_dir / "iterations"
    iters_dir.mkdir(parents=True, exist_ok=True)
    (iters_dir / "custom_model_iter0.py").write_text(best_code, encoding="utf-8")
    init_info = _inspect_model_code(best_code)
    log(f"[codegen][iter 0] snapshot saved -> models={init_info['models']} | features={init_info['features']}")

    best_score = _metric_score(best_metrics, task_type)
    prev_opt_error = ""
    for opt_round in range(1, improve_rounds + 1):
        if _is_near_ceiling(best_metrics, task_type):
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] score already near ceiling ({best_metrics}); skipping further rounds.")
            break
        log(f"[codegen][iterate {opt_round}/{improve_rounds}] optimizing features, algorithms & tuning beyond {best_metrics}...")
        opt_prompt = _build_optimize_prompt(
            effective_prompt,
            meta,
            best_code,
            best_metrics,
            opt_round,
            improve_rounds,
            prev_error=prev_opt_error,
        )
        opt_reply = ollama_client.chat(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": opt_prompt}],
            temperature=min(0.45, 0.25 + 0.1 * (opt_round - 1)),
            num_predict=_CODEGEN_MAX_TOKENS,
            timeout=600,
        )
        if not opt_reply:
            prev_opt_error = ollama_client.get_last_error() or "Optimization call returned empty response."
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] {prev_opt_error}; keeping current best.")
            result.optimization_history.append({"round": opt_round, "status": "empty", "error": prev_opt_error})
            continue

        oblocks = ollama_client.extract_python_blocks(opt_reply)
        cand_code = next((b for b in oblocks if "def build_and_train" in b), oblocks[0] if oblocks else None)
        if not cand_code:
            prev_opt_error = "No `build_and_train` block in optimization reply."
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] {prev_opt_error}; keeping current best.")
            result.optimization_history.append({"round": opt_round, "status": "parse_error", "error": prev_opt_error})
            continue

        def _code_fingerprint(src: str) -> str:
            try:
                return ast.dump(ast.parse(src))
            except SyntaxError:
                return re.sub(r"\s+", " ", src).strip()

        same_code = _code_fingerprint(cand_code) == _code_fingerprint(best_code)
        missing_ensemble = opt_round >= 2 and task_type in ("classification", "regression") and ("Stacking" not in cand_code and "Voting" not in cand_code)
        if same_code or missing_ensemble:
            nudge = (
                "You echoed the exact same code unchanged!" if same_code
                else "You did NOT include a `Stacking` or `Voting` ensemble in Iteration 2!"
            )
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] {nudge} requesting genuine modification...")
            nudge_reply = ollama_client.chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"{opt_prompt}\n\nIMPORTANT CORRECTION: {nudge} "
                            "Do NOT copy the previous `custom_model.py` verbatim. Modify `engineer_features` and/or add `StackingClassifier`/`StackingRegressor` "
                            "and `VotingClassifier`/`VotingRegressor` plus tuned hyperparameters to try to beat the current best."
                        ),
                    },
                ],
                temperature=0.45,
                num_predict=_CODEGEN_MAX_TOKENS,
                timeout=600,
            )
            if nudge_reply:
                nblocks = ollama_client.extract_python_blocks(nudge_reply)
                ncand = next((b for b in nblocks if "def build_and_train" in b), nblocks[0] if nblocks else None)
                if ncand:
                    cand_code = ncand

        if _code_fingerprint(cand_code) == _code_fingerprint(best_code):
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] code still unchanged from best; skipping redundant training.")
            result.optimization_history.append({"round": opt_round, "status": "unchanged"})
            continue

        (iters_dir / f"custom_model_iter{opt_round}.py").write_text(cand_code, encoding="utf-8")
        cand_info = _inspect_model_code(cand_code)
        log(f"[codegen][iterate {opt_round}/{improve_rounds}] trying models={cand_info['models']} | features={cand_info['features']}")

        ok = False
        cand_metrics: dict[str, Any] = {}
        cand_smoke: dict[str, Any] = {}
        elapsed = 0.0
        err_msg = ""
        for opt_try in range(3):
            ok, cand_metrics, cand_smoke, elapsed, err_msg = _execute_and_verify(
                cand_code,
                custom_path,
                train_path,
                infer_path,
                metrics_path,
                job_dir,
                artifacts_dir,
                sample_payload,
                run_label=f"iterate {opt_round}/{improve_rounds}" + (f" fix {opt_try}" if opt_try else ""),
                log=log,
            )
            if ok or opt_try >= 2:
                break
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] inline repair {opt_try + 1}/2 for: {err_msg[-200:]}")
            fix_reply = ollama_client.chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _build_repair_prompt(effective_prompt, task_type, meta, cand_code, err_msg)},
                ],
                temperature=0.25,
                num_predict=_CODEGEN_MAX_TOKENS,
                timeout=600,
            )
            if not fix_reply:
                break
            fblocks = ollama_client.extract_python_blocks(fix_reply)
            fcand = next((b for b in fblocks if "def build_and_train" in b), fblocks[0] if fblocks else None)
            if not fcand:
                break
            cand_code = fcand
            (iters_dir / f"custom_model_iter{opt_round}.py").write_text(cand_code, encoding="utf-8")
            cand_info = _inspect_model_code(cand_code)

        if not ok:
            prev_opt_error = err_msg
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] candidate failed ({err_msg[-240:]}); keeping best ({best_metrics}).")
            result.optimization_history.append({"round": opt_round, "status": "error", "error": err_msg, **cand_info})
            continue

        prev_opt_error = ""
        cand_score = _metric_score(cand_metrics, task_type)
        if cand_score > best_score:
            best_score = cand_score
            best_code = custom_path.read_text(encoding="utf-8") if custom_path.exists() else cand_code
            best_metrics = cand_metrics
            best_smoke = cand_smoke
            best_train_seconds = elapsed
            best_model_bytes = model_pkl_path.read_bytes() if model_pkl_path.exists() else None
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] IMPROVED -> {best_metrics}")
            result.optimization_history.append({"round": opt_round, "status": "improved", "metrics": cand_metrics, **cand_info})
        else:
            log(f"[codegen][iterate {opt_round}/{improve_rounds}] no improvement ({cand_metrics}); keeping best ({best_metrics}).")
            result.optimization_history.append({"round": opt_round, "status": "kept_best", "metrics": cand_metrics, **cand_info})

    # Ensure artifacts on disk match the winning iteration
    custom_path.write_text(best_code, encoding="utf-8")
    if best_model_bytes is not None:
        model_pkl_path.write_bytes(best_model_bytes)

    metrics = dict(best_metrics)
    metrics["codegen_model"] = ollama_client.OLLAMA_MODEL
    metrics["codegen_attempts"] = best_attempt
    metrics["codegen_iterations"] = 1 + len(result.optimization_history)
    metrics["self_repaired"] = result.repaired
    metrics["train_seconds"] = best_train_seconds
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    result.metrics = metrics
    result.sample_prediction = best_smoke
    result.train_script_path = str(train_path)
    result.infer_script_path = str(infer_path)

    model_files: dict[str, str] = {"train_custom.py": str(train_path)}
    for p in artifacts_dir.iterdir():
        if p.is_file() and p.name != "metrics.json":
            model_files[p.name] = str(p)
        elif p.is_dir() and p.name != "__pycache__":
            model_files[p.name] = str(p)
    result.model_files = model_files
    log(f"[codegen] SUCCESS (attempt={best_attempt}, iterations={metrics['codegen_iterations']}, repaired={result.repaired}) — metrics={metrics}")
    return result
