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
    "Given a user prompt, dataset schema/fact sheet, and hardware profile (or a traceback report), "
    "write a clean, complete `build_and_train(train_df, val_df, feature_cols, target_col)` function "
    "using scikit-learn Pipelines (or PyTorch/scipy) with proper missing-value imputation, categorical "
    "encoding, and domain feature engineering via FunctionTransformer inside the Pipeline."
)


@dataclass
class CodeGenResult:
    train_script_path: str = ""
    infer_script_path: str = ""
    artifacts_dir: str = ""
    attempts: int = 0
    repaired: bool = False
    repair_history: list[dict[str, Any]] = field(default_factory=list)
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
    return json.dumps(meta, indent=2, default=str), sample_payload, meta


def _build_contract_prompt(fact_json: str, meta: dict[str, Any]) -> str:
    task = meta.get("intent_task", "classification")
    num_cols = meta.get("numeric_columns") or []
    cat_cols = meta.get("categorical_columns") or []
    return (
        f"Data & Environment Fact Sheet:\n{fact_json}\n\n"
        f"Task Type: `{task}`\n"
        f"NUM_COLS = {json.dumps(num_cols)}\n"
        f"CAT_COLS = {json.dumps(cat_cols)}\n\n"
        "Output ONLY ONE ```python``` code block defining `build_and_train(train_df, val_df, feature_cols, target_col)`.\n\n"
        "Strict Rules (follow every rule carefully):\n"
        "1. File I/O, paths, `pickle`, `metrics.json`, and FastAPI serving are handled automatically by the caller — "
        "do NOT read CSV files, do NOT write files, and do NOT use `os.environ` or `argparse`.\n"
        "2. Return `(fitted_model, metrics_dict)`:\n"
        "   - `fitted_model` MUST be a single `sklearn.pipeline.Pipeline` whose `.predict(X_df)` accepts a raw `pd.DataFrame` "
        "with columns `feature_cols` (`train_df[feature_cols]`, `val_df[feature_cols]`).\n"
        "   - NEVER call `prep.fit_transform()` before wrapping `prep` inside `Pipeline` — pass the raw `train_df[feature_cols]` DataFrame "
        "straight into `pipe.fit(X_train, y_train)` and `pipe.predict(X_val)`!\n"
        "   - Use `num_cols = [c for c in NUM_COLS if c in feature_cols]` and `cat_cols = [c for c in CAT_COLS if c in feature_cols]` inside `ColumnTransformer`.\n"
        "   - Always encode `cat_cols` with `Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])`.\n"
        "3. If you add custom feature engineering (e.g. HHMM clock conversion, ratios, interactions), implement it as a top-level function "
        "wrapped in `FunctionTransformer(add_features, validate=False)` as step 1 of `Pipeline` AND select updated numeric/categorical columns safely inside `ColumnTransformer` via `make_column_selector` (from `sklearn.compose`) so `pipe.predict(raw_df)` works identically at test & inference time!\n"
        "4. `metrics_dict` MUST be a dict of Python `float` metrics on `val_df` (e.g. `{'rmse': ..., 'mae': ..., 'r2': ...}` for regression; "
        "`{'accuracy': ..., 'f1': ...}` for classification; `{'silhouette_score': ...}` for clustering)."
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


def _diag_hint(err: str) -> str:
    hints = []
    m = re.search(r"NameError: name '([A-Za-z0-9_]+)' is not defined", err)
    if m:
        sym = m.group(1)
        hints.append(f"- Root cause hint: `{sym}` is not defined — add `import {sym}` at top of `custom_model.py`.")
    if "Specifying the columns using strings is only supported for dataframes" in err:
        hints.append("- Root cause hint: you called `prep.fit_transform()` before passing into `Pipeline`, turning the DataFrame into a NumPy array! Pass the raw DataFrame directly into `pipe = Pipeline([('prep', prep), ('model', model)]); pipe.fit(train_df[feature_cols], train_df[target_col])`.")
    if "median strategy with non-numeric data" in err:
        hints.append("- Root cause hint: use `make_column_selector(dtype_include=np.number)` and `make_column_selector(dtype_exclude=np.number)` (or `NUM_COLS` and `CAT_COLS`), never numeric `SimpleImputer(strategy='median')` on string columns.")
    elif "could not convert string to float" in err:
        hints.append("- Root cause hint: categorical strings reached a numeric estimator/imputer — encode string features with `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` and use a Classifier for string targets.")
    if "sklearn.imputer" in err:
        hints.append("- Root cause hint: use `from sklearn.impute import SimpleImputer` (not `sklearn.imputer`).")
    if "features as input" in err or ("expecting" in err and "features" in err):
        hints.append("- Root cause hint: fit ONE `Pipeline` on `train_df[feature_cols]` only, and call `pipe.predict(val_df[feature_cols])` — never call `fit_transform()` separately on `val_df`.")
    return ("\n" + "\n".join(hints)) if hints else ""


def run(
    job_dir: Path,
    profile,
    intent,
    hardware,
    prompt: str = "",
    max_attempts: int = 6,
    log=print,
) -> CodeGenResult:
    """Execute autonomous code-gen + traceback self-repair powered by autollm-coder-3b."""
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

    custom_path = artifacts_dir / "custom_model.py"
    train_path = job_dir / "train_custom.py"
    infer_path = artifacts_dir / "infer_custom.py"
    metrics_path = artifacts_dir / "metrics.json"

    _write_train_harness(train_path, artifacts_dir, metrics_path, meta)
    _write_infer_wrapper(infer_path, meta)

    log(f"[codegen] generating `build_and_train(...)` with {ollama_client.OLLAMA_MODEL}...")
    raw_reply = ollama_client.chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_contract_prompt(fact_json, meta)},
        ],
        temperature=0.2,
        num_predict=1600,
        timeout=600,
    )
    if not raw_reply:
        raise RuntimeError(
            ollama_client.get_last_error() or f"{ollama_client.OLLAMA_MODEL} returned an empty response."
        )

    blocks = ollama_client.extract_python_blocks(raw_reply)
    custom_code = next((b for b in blocks if "def build_and_train" in b), blocks[0] if blocks else None)

    last_error = ""
    metrics: dict[str, Any] = {}
    t0 = time.time()

    for attempt in range(1, max_attempts + 1):
        result.attempts = attempt
        if attempt > 1:
            result.repaired = True
            temp = min(0.5, 0.2 + 0.08 * (attempt - 2))
            log(f"[codegen][repair {attempt}/{max_attempts}] feeding error back to {ollama_client.OLLAMA_MODEL}...")
            repair_prompt = (
                f"REPAIR TASK\n"
                f"Task Goal: {effective_prompt}\n"
                f"Task Type: `{meta.get('intent_task', 'classification')}`\n"
                f"NUM_COLS = {json.dumps(meta.get('numeric_columns') or [])}\n"
                f"CAT_COLS = {json.dumps(meta.get('categorical_columns') or [])}\n\n"
                f"Failing `custom_model.py`:\n```python\n{custom_code or '# missing'}\n```\n\n"
                f"Execution Traceback:\n{last_error}{_diag_hint(last_error)}\n\n"
                "Diagnose the root cause and output ONLY ONE corrected ```python``` block for the entire `custom_model.py` "
                "file defining `def build_and_train(train_df, val_df, feature_cols, target_col):` and returning `(fitted_pipeline, metrics_dict)`."
            )
            repaired_reply = ollama_client.chat(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": repair_prompt}],
                temperature=temp,
                num_predict=1600,
                timeout=600,
            )
            if not repaired_reply:
                last_error = ollama_client.get_last_error() or "Repair call returned empty response."
                log(f"[codegen][repair {attempt}/{max_attempts}] {last_error}")
                result.repair_history.append({"attempt": attempt, "error": last_error})
                continue
            rblocks = ollama_client.extract_python_blocks(repaired_reply)
            cand = next((b for b in rblocks if "def build_and_train" in b), rblocks[0] if rblocks else None)
            if cand:
                custom_code = cand

        if not custom_code or "def build_and_train" not in custom_code:
            last_error = "Model did not define `def build_and_train(train_df, val_df, feature_cols, target_col):`."
            log(f"[codegen][attempt {attempt}] {last_error}")
            result.repair_history.append({"attempt": attempt, "error": last_error})
            continue

        custom_path.write_text(custom_code, encoding="utf-8")

        try:
            py_compile.compile(str(custom_path), doraise=True)
        except py_compile.PyCompileError as exc:
            last_error = f"SyntaxError in custom_model.py: {exc}"
            log(f"[codegen][attempt {attempt}] {last_error}")
            result.repair_history.append({"attempt": attempt, "error": last_error})
            continue

        if metrics_path.exists():
            metrics_path.unlink()
        log(f"[codegen][attempt {attempt}] executing train_custom.py...")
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
            last_error = "TimeoutExpired: training exceeded 300s limit."
            log(f"[codegen][attempt {attempt}] {last_error}")
            result.repair_history.append({"attempt": attempt, "error": last_error})
            continue

        if proc.returncode != 0:
            err_txt = (proc.stderr or proc.stdout or "non-zero exit").strip()
            last_error = _trim_traceback(err_txt, 1800)
            log(f"[codegen][attempt {attempt}] runtime error:\n{last_error[-400:]}")
            result.repair_history.append({"attempt": attempt, "error": last_error})
            continue

        try:
            metrics = _sanitize_metrics(json.loads(metrics_path.read_text(encoding="utf-8")))
            assert isinstance(metrics, dict) and len(metrics) > 0
        except Exception as exc:  # noqa: BLE001
            last_error = f"ContractError: invalid metrics.json ({exc})."
            log(f"[codegen][attempt {attempt}] {last_error}")
            result.repair_history.append({"attempt": attempt, "error": last_error})
            continue

        ok_smoke, smoke_out = _run_smoke_test(infer_path, sample_payload, cwd=artifacts_dir)
        if not ok_smoke:
            last_error = f"InferenceSmokeTestFailed:\n{smoke_out}"
            log(f"[codegen][attempt {attempt}] {last_error[-400:]}")
            result.repair_history.append({"attempt": attempt, "error": last_error})
            continue

        # Success!
        metrics["codegen_model"] = ollama_client.OLLAMA_MODEL
        metrics["codegen_attempts"] = attempt
        metrics["self_repaired"] = result.repaired
        metrics["train_seconds"] = round(time.time() - t0, 2)
        result.metrics = metrics
        result.sample_prediction = smoke_out
        result.train_script_path = str(train_path)
        result.infer_script_path = str(infer_path)

        model_files: dict[str, str] = {"train_custom.py": str(train_path)}
        for p in artifacts_dir.iterdir():
            if p.is_file() and p.name != "metrics.json":
                model_files[p.name] = str(p)
            elif p.is_dir() and p.name != "__pycache__":
                model_files[p.name] = str(p)
        result.model_files = model_files
        log(f"[codegen] SUCCESS on attempt {attempt} (repaired={result.repaired}) — metrics={metrics}")
        return result

    raise RuntimeError(f"Autonomous Code-Gen failed after {max_attempts} attempts. Last error:\n{last_error}")
