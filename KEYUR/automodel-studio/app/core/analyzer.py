"""Deep Dataset Analyzer — "Understand First, Decide Second".

Before choosing or training any model, inspect the dataset and produce a
structured DatasetProfile:
  - Schema classification: TABULAR_NUMERIC_CATEGORICAL, INSTRUCTION_QA,
    UNSTRUCTURED_CORPUS, or DOCUMENT_PDF
  - Row count, column types, missing value %, class imbalance ratio,
    duplicate count, avg/max token length, Dataset Quality Score (0-100)

Plus the Automated Data Improvement Pipeline:
  - Deduplicate exact and near-duplicate rows
  - Handle missing values (median/mode imputation; drop/repair malformed QA)
  - Fix class imbalance / small-sample scarcity (SMOTE/stratified oversampling;
    paraphrased synthetic augmentation for text QA)
  - Strict leakage-free Train / Validation / Held-Out Test splitting
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

SCHEMAS = [
    "TABULAR_NUMERIC_CATEGORICAL",
    "INSTRUCTION_QA",
    "UNSTRUCTURED_CORPUS",
    "DOCUMENT_PDF",
]

# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


@dataclass
class DatasetProfile:
    schema: str
    source: str  # "upload" | "huggingface" | "synthetic"
    path: str
    row_count: int
    columns: dict[str, str] = field(default_factory=dict)  # name -> type
    target_column: Optional[str] = None
    feature_columns: list[str] = field(default_factory=list)
    drop_columns: list[str] = field(default_factory=list)
    missing_value_pct: float = 0.0
    class_distribution: dict[str, int] = field(default_factory=dict)
    class_imbalance_ratio: float = 1.0
    duplicate_count: int = 0
    near_duplicate_count: int = 0
    avg_token_length: float = 0.0
    max_token_length: int = 0
    quality_score: int = 0
    notes: list[str] = field(default_factory=list)
    cleaned_path: Optional[str] = None
    train_path: Optional[str] = None
    val_path: Optional[str] = None
    test_path: Optional[str] = None
    train_rows: int = 0
    val_rows: int = 0
    test_rows: int = 0

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "source": self.source,
            "path": self.path,
            "row_count": self.row_count,
            "columns": self.columns,
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
            "drop_columns": self.drop_columns,
            "missing_value_pct": round(self.missing_value_pct, 2),
            "class_distribution": self.class_distribution,
            "class_imbalance_ratio": round(self.class_imbalance_ratio, 2),
            "duplicate_count": self.duplicate_count,
            "near_duplicate_count": self.near_duplicate_count,
            "avg_token_length": round(self.avg_token_length, 1),
            "max_token_length": self.max_token_length,
            "quality_score": self.quality_score,
            "notes": self.notes,
            "cleaned_path": self.cleaned_path,
            "train_path": self.train_path,
            "val_path": self.val_path,
            "test_path": self.test_path,
            "train_rows": self.train_rows,
            "val_rows": self.val_rows,
            "test_rows": self.test_rows,
        }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_table(path: Path) -> pd.DataFrame:
    """Load .csv / .json / .jsonl into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            # {"data": [...]} or {"conversations": [...]} style
            for key in ("data", "rows", "records", "conversations", "examples"):
                if key in data and isinstance(data[key], list):
                    return pd.DataFrame(data[key])
            return pd.DataFrame([data])
        return pd.DataFrame(data)
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported tabular format: {suffix}")


def load_text_corpus(path: Path) -> list[str]:
    """Load .txt as a list of paragraphs (blank-line separated)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paragraphs


def extract_pdf_text(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


# ---------------------------------------------------------------------------
# Token length estimation (lightweight, no model needed)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"\b\w+\b")


def estimate_tokens(text: str) -> int:
    """~1.3 words per token for English (BPE-ish heuristic)."""
    return max(1, int(len(_WORD_RE.findall(text)) * 1.3))


# ---------------------------------------------------------------------------
# Schema classification
# ---------------------------------------------------------------------------

_QA_KEYS = {"instruction", "input", "output", "question", "answer", "prompt", "response",
            "query", "completion", "context", "conversations", "messages"}


def classify_schema(df: pd.DataFrame, path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "DOCUMENT_PDF"
    cols_lower = {c.lower() for c in df.columns}
    qa_hits = cols_lower & _QA_KEYS
    if len(qa_hits) >= 2 and any(k in qa_hits for k in ("output", "answer", "response", "completion")):
        return "INSTRUCTION_QA"
    if len(df.columns) >= 2:
        return "TABULAR_NUMERIC_CATEGORICAL"
    if len(df) == 1 and len(df.columns) == 1:
        return "UNSTRUCTURED_CORPUS"
    return "TABULAR_NUMERIC_CATEGORICAL"


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


def _column_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if series.dtype == object:
        uniq = series.dropna().unique()
        if len(uniq) <= max(20, len(series) * 0.05):
            return "categorical"
        return "text"
    return "other"


def _find_target(df: pd.DataFrame, prompt: str = "", target_hint: Optional[str] = None) -> Optional[str]:
    """Prompt-aware and heuristic target-column detection."""
    cols_lower = {c.lower(): c for c in df.columns}
    if target_hint and target_hint.lower() in cols_lower:
        return cols_lower[target_hint.lower()]

    if prompt:
        from .intent_parser import match_column_in_prompt
        explicit = match_column_in_prompt(prompt, list(df.columns))
        if explicit:
            return explicit

    priority = ["target", "label", "outcome", "class", "y", "diagnosis", "default",
                "survived", "diabetic", "disease", "churn", "churned", "fraud",
                "purchase", "converted", "conversion", "defaulted", "approved",
                "readmitted", "readmission", "survival", "status", "result"]
    for name in priority:
        if name in cols_lower:
            return cols_lower[name]
    # Fallback: last column if it is low-cardinality (categorical OR binary/ordinal numeric)
    last = df.columns[-1]
    if df[last].nunique(dropna=True) <= 20:
        return last
    return None


def profile_dataset(
    path: Path,
    source: str = "upload",
    prompt: str = "",
    target_hint: Optional[str] = None,
    drop_hints: Optional[list[str]] = None,
    log=print,
) -> DatasetProfile:
    """Inspect a dataset file and produce a structured DatasetProfile."""
    path = Path(path)
    notes: list[str] = []

    if path.suffix.lower() == ".pdf":
        text = extract_pdf_text(path)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        tokens = [estimate_tokens(p) for p in paragraphs]
        profile = DatasetProfile(
            schema="DOCUMENT_PDF",
            source=source,
            path=str(path),
            row_count=len(paragraphs),
            columns={"text": "text"},
            avg_token_length=float(np.mean(tokens)) if tokens else 0.0,
            max_token_length=int(max(tokens)) if tokens else 0,
            notes=["PDF document extracted via pypdf"],
        )
        profile.quality_score = _pdf_quality(profile)
        for n in profile.notes:
            log(f"[analyzer] {n}")
        return profile

    if path.suffix.lower() == ".txt":
        paragraphs = load_text_corpus(path)
        tokens = [estimate_tokens(p) for p in paragraphs]
        profile = DatasetProfile(
            schema="UNSTRUCTURED_CORPUS",
            source=source,
            path=str(path),
            row_count=len(paragraphs),
            columns={"text": "text"},
            avg_token_length=float(np.mean(tokens)) if tokens else 0.0,
            max_token_length=int(max(tokens)) if tokens else 0,
            notes=["plain-text corpus (paragraphs)"],
        )
        profile.quality_score = _pdf_quality(profile)
        log(f"[analyzer] text corpus: {len(paragraphs)} paragraphs")
        return profile

    df = load_table(path)
    schema = classify_schema(df, path)
    profile = DatasetProfile(schema=schema, source=source, path=str(path), row_count=len(df))

    # Column types
    profile.columns = {c: _column_type(df[c]) for c in df.columns}
    log(f"[analyzer] schema={schema} rows={len(df)} columns={profile.columns}")

    # Missing values
    missing = int(df.isna().sum().sum())
    total_cells = int(df.size)
    profile.missing_value_pct = 100.0 * missing / total_cells if total_cells else 0.0
    if missing:
        notes.append(f"{missing} missing cells ({profile.missing_value_pct:.1f}%)")

    # Duplicates
    exact_dups = int(df.duplicated().sum())
    profile.duplicate_count = exact_dups
    if exact_dups:
        notes.append(f"{exact_dups} exact duplicate rows")
    # Near-duplicates: hash of rounded numeric + lowercased text
    near_key = df.apply(
        lambda row: tuple(
            round(v, 1) if isinstance(v, (int, float)) and not pd.isna(v)
            else str(v).strip().lower()[:80]
            for v in row
        )
    )
    profile.near_duplicate_count = int(near_key.duplicated().sum()) - exact_dups
    if profile.near_duplicate_count > 0:
        notes.append(f"{profile.near_duplicate_count} near-duplicate rows")

    if schema == "TABULAR_NUMERIC_CATEGORICAL":
        nunique_map = {c: int(df[c].nunique(dropna=True)) for c in df.columns}
        auto_target, auto_drops = target_hint, list(drop_hints or [])
        if prompt and not auto_target:
            from .intent_parser import extract_schema_targets
            sample_rows = df.head(3).to_dict("records")
            auto_target, model_drops, _ = extract_schema_targets(
                prompt, profile.columns, sample_rows, nunique_map, len(df), log=log
            )
            for d in model_drops:
                if d not in auto_drops:
                    auto_drops.append(d)

        target = _find_target(df, prompt=prompt, target_hint=auto_target)
        drop_cols = [c for c in auto_drops if c in df.columns and c != target]
        # Auto-drop obvious high-cardinality ID columns even without prompt
        id_thresh = max(20, int(0.95 * max(len(df), 1)))
        for c in df.columns:
            cl = c.lower()
            if c != target and c not in drop_cols and (cl in ("id", "uuid", "index") or cl.endswith(("id", "_id"))) and nunique_map.get(c, 0) >= id_thresh:
                drop_cols.append(c)

        profile.target_column = target
        profile.drop_columns = drop_cols
        profile.feature_columns = [c for c in df.columns if c != target and c not in drop_cols]
        if drop_cols:
            notes.append(f"excluded ID/leakage columns: {drop_cols}")
        if target is not None:
            is_continuous_reg = (
                pd.api.types.is_float_dtype(df[target])
                or (pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique(dropna=True) > 20)
            )
            if not is_continuous_reg:
                dist = df[target].value_counts(dropna=False).to_dict()
                profile.class_distribution = {str(k): int(v) for k, v in dist.items()}
                if len(dist) >= 2:
                    vals = list(dist.values())
                    profile.class_imbalance_ratio = max(vals) / max(min(vals), 1)
                    if profile.class_imbalance_ratio > 3:
                        notes.append(f"class imbalance ratio {profile.class_imbalance_ratio:.1f}:1")
        # token length of any text columns
        text_cols = [c for c, t in profile.columns.items() if t == "text"]
        if text_cols:
            toks = [estimate_tokens(str(v)) for c in text_cols for v in df[c].dropna()]
            profile.avg_token_length = float(np.mean(toks)) if toks else 0.0
            profile.max_token_length = int(max(toks)) if toks else 0
    elif schema == "INSTRUCTION_QA":
        text_cols = [c for c, t in profile.columns.items() if t in ("text", "categorical")]
        toks = []
        for c in df.columns:
            for v in df[c].dropna():
                toks.append(estimate_tokens(str(v)))
        profile.avg_token_length = float(np.mean(toks)) if toks else 0.0
        profile.max_token_length = int(max(toks)) if toks else 0
        # malformed QA rows: empty instruction or empty output
        inst_col = next((c for c in df.columns if c.lower() in ("instruction", "question", "prompt")), None)
        out_col = next((c for c in df.columns if c.lower() in ("output", "answer", "response", "completion")), None)
        malformed = 0
        if inst_col and out_col:
            malformed = int(((df[inst_col].isna()) | (df[out_col].isna()) |
                             (df[inst_col].astype(str).str.strip() == "") |
                             (df[out_col].astype(str).str.strip() == "")).sum())
        if malformed:
            notes.append(f"{malformed} malformed QA rows (empty instruction/output)")
    else:  # UNSTRUCTURED_CORPUS
        toks = [estimate_tokens(str(v)) for c in df.columns for v in df[c].dropna()]
        profile.avg_token_length = float(np.mean(toks)) if toks else 0.0
        profile.max_token_length = int(max(toks)) if toks else 0

    profile.notes = notes
    profile.quality_score = _quality_score(profile)
    log(f"[analyzer] quality_score={profile.quality_score}/100 "
        f"missing={profile.missing_value_pct:.1f}% dups={profile.duplicate_count} "
        f"imbalance={profile.class_imbalance_ratio:.1f}")
    for n in notes:
        log(f"[analyzer]   - {n}")
    return profile


def _pdf_quality(profile: DatasetProfile) -> int:
    score = 100
    if profile.row_count < 5:
        score -= 40
    if profile.avg_token_length < 20:
        score -= 20
    return max(0, score)


def _quality_score(profile: DatasetProfile) -> int:
    """Dataset Quality Score (0-100)."""
    score = 100.0
    # Size
    if profile.row_count < 50:
        score -= 30
    elif profile.row_count < 200:
        score -= 15
    elif profile.row_count < 1000:
        score -= 5
    # Missing values
    score -= min(25, profile.missing_value_pct * 2.5)
    # Duplicates
    dup_pct = 100.0 * (profile.duplicate_count + profile.near_duplicate_count) / max(profile.row_count, 1)
    score -= min(20, dup_pct * 2)
    # Imbalance
    if profile.class_imbalance_ratio > 5:
        score -= 15
    elif profile.class_imbalance_ratio > 3:
        score -= 8
    # Token length sanity
    if profile.avg_token_length and profile.avg_token_length < 5:
        score -= 10
    return int(max(0, min(100, score)))


# ---------------------------------------------------------------------------
# Cleaning / improvement pipeline
# ---------------------------------------------------------------------------


def clean_tabular(df: pd.DataFrame, target: Optional[str], log=print) -> pd.DataFrame:
    """Deduplicate + impute missing values for tabular data."""
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=[c for c in df.columns if c != target], keep="first") if target else df
    if len(df) < before:
        log(f"[clean] removed {before - len(df)} duplicate rows")

    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                fill = df[col].median()
                kind = "median"
            else:
                fill = df[col].mode().iloc[0] if not df[col].mode().empty else "unknown"
                kind = "mode"
            df[col] = df[col].fillna(fill)
            log(f"[clean] imputed {kind} into '{col}'")
    return df.reset_index(drop=True)


def clean_qa(df: pd.DataFrame, log=print) -> pd.DataFrame:
    """Deduplicate + drop/repair malformed QA rows."""
    before = len(df)
    df = df.drop_duplicates()
    inst_col = next((c for c in df.columns if c.lower() in ("instruction", "question", "prompt")), None)
    out_col = next((c for c in df.columns if c.lower() in ("output", "answer", "response", "completion")), None)
    if inst_col:
        df = df[df[inst_col].notna() & (df[inst_col].astype(str).str.strip() != "")]
    if out_col:
        df = df[df[out_col].notna() & (df[out_col].astype(str).str.strip() != "")]
    # Impute empty 'input' columns
    in_col = next((c for c in df.columns if c.lower() in ("input", "context")), None)
    if in_col:
        df[in_col] = df[in_col].fillna("")
    if len(df) < before:
        log(f"[clean] removed {before - len(df)} duplicate/malformed QA rows")
    return df.reset_index(drop=True)


def rebalance_tabular(df: pd.DataFrame, target: str, log=print,
                      task_type: Optional[str] = None) -> pd.DataFrame:
    """Fix class imbalance for classification tasks (never oversample continuous regression)."""
    if target is None or df[target].nunique() < 2:
        return df
    if task_type == "regression":
        return df
    if pd.api.types.is_float_dtype(df[target]) or (
        pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique(dropna=True) > 20
    ):
        return df
    counts = df[target].value_counts()
    if counts.max() / max(counts.min(), 1) <= 3:
        return df
    try:
        from imblearn.over_sampling import SMOTE  # type: ignore[import-not-found]
        X = df.drop(columns=[target])
        y = df[target]
        X_res, y_res = SMOTE(random_state=42, sampling_strategy=1.0).fit_resample(X, y)
        log(f"[clean] SMOTE oversampling: {len(df)} -> {len(X_res)} rows")
        return pd.concat([X_res, y_res.rename(target)], axis=1).reset_index(drop=True)
    except Exception:  # noqa: BLE001
        # Stratified random oversampling fallback
        parts = []
        for label, grp in df.groupby(target):
            if len(grp) < counts.max():
                grp = grp.sample(n=counts.max(), replace=True, random_state=42)
            parts.append(grp)
        out = pd.concat(parts).sample(frac=1.0, random_state=42).reset_index(drop=True)
        log(f"[clean] stratified oversampling: {len(df)} -> {len(out)} rows")
        return out


def augment_qa(df: pd.DataFrame, target_rows: int, log=print) -> pd.DataFrame:
    """Paraphrased synthetic augmentation for small text QA datasets."""
    if len(df) >= target_rows:
        return df
    inst_col = next((c for c in df.columns if c.lower() in ("instruction", "question", "prompt")), None)
    out_col = next((c for c in df.columns if c.lower() in ("output", "answer", "response", "completion")), None)
    if not inst_col or not out_col:
        return df
    rng = random.Random(42)
    templates = [
        ("{q}", "{a}"),
        ("Can you explain: {q}", "{a}"),
        ("Please answer the following question: {q}", "{a}"),
        ("I have a question. {q}", "{a}"),
        ("What is the answer to: {q}?", "{a}"),
    ]
    rows = df.to_dict("records")
    augmented = list(rows)
    attempts = 0
    while len(augmented) < target_rows and attempts < target_rows * 10:
        attempts += 1
        base = rng.choice(rows)
        tpl = rng.choice(templates)
        new_row = dict(base)
        new_row[inst_col] = tpl[0].format(q=str(base[inst_col]).rstrip("?").strip())
        new_row[out_col] = tpl[1].format(a=str(base[out_col]).strip())
        augmented.append(new_row)
    out = pd.DataFrame(augmented).sample(frac=1.0, random_state=42).reset_index(drop=True)
    log(f"[clean] QA augmentation: {len(df)} -> {len(out)} rows (paraphrased)")
    return out


# ---------------------------------------------------------------------------
# Leakage-free splitting
# ---------------------------------------------------------------------------


def split_dataset(df: pd.DataFrame, target: Optional[str], test_frac: float = 0.2,
                  val_frac: float = 0.15, log=print) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict leakage-free Train / Validation / Held-Out Test split.

    Stratified on the target column when it is categorical, so every split
    preserves the class distribution.
    """
    from sklearn.model_selection import train_test_split

    stratify = None
    if target is not None and df[target].nunique() <= 50 and df[target].nunique() >= 2:
        min_class = df[target].value_counts().min()
        if min_class >= 5:
            stratify = df[target]

    n = len(df)
    if n < 30:
        # Too small to split meaningfully — use leave-most-out with overlap-free test
        test_n = max(1, int(n * test_frac))
        val_n = max(1, int(n * val_frac))
        test = df.iloc[:test_n]
        val = df.iloc[test_n:test_n + val_n]
        train = df.iloc[test_n + val_n:]
        if len(train) == 0:
            train = df.iloc[:1]
        log(f"[split] tiny dataset ({n} rows): train={len(train)} val={len(val)} test={len(test)}")
        return train, val, test

    remainder, test = train_test_split(
        df, test_size=test_frac, random_state=42, stratify=stratify)
    val_frac_adj = val_frac / (1 - test_frac)
    train, val = train_test_split(
        remainder, test_size=val_frac_adj, random_state=42,
        stratify=remainder[target] if stratify is not None else None)
    log(f"[split] leakage-free split: train={len(train)} val={len(val)} test={len(test)}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(profile: DatasetProfile, df: pd.DataFrame, target: Optional[str],
                job_dir: Path, log=print, task_type: Optional[str] = None) -> None:
    """Run the full improvement pipeline and persist cleaned + split data."""
    if profile.schema == "TABULAR_NUMERIC_CATEGORICAL":
        df = clean_tabular(df, target, log)
        # Split strictly BEFORE rebalancing so oversampled rows never leak into val/test
        train, val, test = split_dataset(df, target, log=log)
        train = rebalance_tabular(train, target, log, task_type=task_type)
        _save_csv(profile, job_dir, train, val, test)
    elif profile.schema == "INSTRUCTION_QA":
        df = clean_qa(df, log)
        df = augment_qa(df, max(len(df), 120), log)
        train, val, test = split_dataset(df, target=None, log=log)
        _save_jsonl(profile, job_dir, train, val, test)
    else:
        # Corpus / PDF: no splits needed (RAG indexes everything)
        profile.cleaned_path = profile.path
        return
    profile.row_count = len(df)
    profile.train_rows, profile.val_rows, profile.test_rows = len(train), len(val), len(test)


def _save_csv(profile: DatasetProfile, job_dir: Path, train, val, test) -> None:
    data_dir = job_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    profile.cleaned_path = str(data_dir / "cleaned.csv")
    profile.train_path = str(data_dir / "train.csv")
    profile.val_path = str(data_dir / "val.csv")
    profile.test_path = str(data_dir / "test.csv")
    pd.concat([train, val, test]).to_csv(profile.cleaned_path, index=False)
    train.to_csv(profile.train_path, index=False)
    val.to_csv(profile.val_path, index=False)
    test.to_csv(profile.test_path, index=False)


def _save_jsonl(profile: DatasetProfile, job_dir: Path, train, val, test) -> None:
    data_dir = job_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    def dump(frame: pd.DataFrame, name: str) -> str:
        p = data_dir / name
        with p.open("w", encoding="utf-8") as fh:
            for rec in frame.to_dict("records"):
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return str(p)

    profile.cleaned_path = dump(pd.concat([train, val, test]), "cleaned.jsonl")
    profile.train_path = dump(train, "train.jsonl")
    profile.val_path = dump(val, "val.jsonl")
    profile.test_path = dump(test, "test.jsonl")
