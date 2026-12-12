
"""Context Understanding Engine — intent parsing with Qwen 2.5 + rule fallback.

The Qwen 2.5 model runs in an isolated subprocess (llm_worker.py) so 100% of
its RAM/VRAM is reclaimed by the OS immediately after intent parsing.
A deterministic rule/linguistic fallback is used when the model is offline
or the subprocess times out.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from .config import CONTEXT_MODEL, test_mode
from . import ollama_client

TASK_TYPES = [
    "classification", "regression", "clustering", "anomaly_detection",
    "time_series", "instruction_qa", "chat", "summarization", "code", "rag",
]

PARADIGMS = [
    "auto", "classical_ml", "from_scratch", "qwen_lora", "rag",
    "cloud_handoff", "autonomous_codegen",
]


class Intent(BaseModel):
    domain: str = "general"
    task_type: str = "instruction_qa"
    paradigm_hint: str = "auto"
    target_size_mb: Optional[int] = None
    language: str = "en"
    epochs: Optional[int] = None
    search_queries: list[str] = Field(default_factory=list)
    model_family: Optional[str] = None
    model_size_b: Optional[float] = None
    zero_training: bool = False
    target_column: Optional[str] = None
    drop_columns: list[str] = Field(default_factory=list)
    source: str = "rules"  # "autollm-coder-3b" | "qwen2.5" | "rules"

    @field_validator("domain")
    @classmethod
    def _check_domain(cls, v: str) -> str:
        v = (v or "general").lower().strip()
        aliases = {
            "healthcare": "medical", "health": "medical", "medicine": "medical",
            "medical": "medical", "finances": "finance", "fintech": "finance",
            "legal": "legal", "law": "legal", "retail": "retail", "ecommerce": "retail",
            "e-commerce": "retail", "education": "education", "edtech": "education",
            "code": "code", "coding": "code", "software": "code",
        }
        return aliases.get(v, v if v in ("medical", "finance", "legal", "retail",
                                         "education", "code", "general") else "general")

    @field_validator("task_type")
    @classmethod
    def _check_task(cls, v: str) -> str:
        return v if v in TASK_TYPES else "instruction_qa"

    @field_validator("paradigm_hint")
    @classmethod
    def _check_paradigm(cls, v: str) -> str:
        return v if v in PARADIGMS else "auto"


# ---------------------------------------------------------------------------
# Deterministic rule / linguistic fallback
# ---------------------------------------------------------------------------

_SIZE_RE = re.compile(r"under\s+([\d.]+)\s*(gb|mb|g|m)\b", re.I)
_MODEL_RE = re.compile(
    r"\b(llama\s*-?\s*3\s*[\.\-]?(\d+(?:\.\d+)?)\s*b|mistral\s*-?\s*(\d+(?:\.\d+)?)\s*b|"
    r"qwen\s*2\.5\s*-?\s*(\d+(?:\.\d+)?)\s*b|(\d+(?:\.\d+)?)\s*b\b)\s*(instruct)?", re.I)
_EPOCHS_RE = re.compile(r"\b(\d+)\s*epochs?\b", re.I)

_DOMAIN_KEYWORDS = {
    "medical": ["medical", "health", "patient", "disease", "clinical", "doctor", "hospital", "symptom"],
    "finance": ["finance", "financial", "fraud", "bank", "trading", "stock", "loan", "credit", "invoice"],
    "legal": ["legal", "contract", "law", "court", "compliance", "policy manual"],
    "retail": ["retail", "e-commerce", "ecommerce", "product", "customer", "churn", "sales"],
    "education": ["education", "student", "exam", "tutor", "learning"],
    "code": ["code", "coding", "programming", "python", "function", "api wrapper"],
    "general": [],
}

_TASK_KEYWORDS = {
    "classification": ["classify", "classification", "predict whether", "detect", "fraud detection", "diagnose", "label"],
    "regression": ["regress", "predict the price", "forecast", "estimate", "predict the value", "house prices", "diabetes prediction"],
    "summarization": ["summar", "abstract", "condense"],
    "code": ["code", "coding", "programming", "generate code", "api wrapper"],
    "chat": ["chat", "assistant", "conversational", "dialogue", "faq"],
    "instruction_qa": ["qa", "question", "answer", "faq", "instruction", "tutor"],
}

_ZERO_TRAINING_KEYWORDS = [
    "zero training", "no training", "without training", "deterministic",
    "pure code", "pure-code", "no pretrained", "no-pretrained", "retrieval only",
    "api wrapper", "rule based", "rule-based",
]

_SCRATCH_KEYWORDS = ["from scratch", "from-scratch", "scratch", "no pretrained weights", "pure code engine", "mini gpt", "minigpt"]
_CLOUD_KEYWORDS = ["cloud", "gpu handoff", "handoff", "colab", "kaggle", "a100", "h100"]


def _extract_size_mb(prompt: str) -> Optional[int]:
    m = _SIZE_RE.search(prompt)
    if not m:
        return None
    value = float(m.group(1))
    unit = m.group(2).lower()
    return int(value * 1024 if unit in ("g", "gb") else value)


def _extract_model(prompt: str) -> tuple[Optional[str], Optional[float]]:
    m = _MODEL_RE.search(prompt)
    if not m:
        return None, None
    text = m.group(0).lower()
    if "llama" in text:
        return "llama-3", float(m.group(3) or 8)
    if "mistral" in text:
        return "mistral", float(m.group(4) or 7)
    if "qwen" in text:
        return "qwen2.5", float(m.group(5) or 1.5)
    return "generic", float(m.group(6))


def _extract_domain(prompt: str) -> str:
    low = prompt.lower()
    for domain, kws in _DOMAIN_KEYWORDS.items():
        if any(k in low for k in kws):
            return domain
    return "general"


def _extract_task(prompt: str, files: list[str]) -> str:
    low = prompt.lower()
    if any(f.lower().endswith(".pdf") for f in files) and any(
        k in low for k in ("document", "pdf", "manual", "citations", "assistant", "qa")
    ):
        return "rag"
    if any(f.lower().endswith((".csv", ".jsonl", ".json")) for f in files):
        if any(k in low for k in ("cluster", "k-means", "kmeans", "dbscan", "segment")):
            return "clustering"
        if any(k in low for k in ("anomaly", "anomalies", "outlier", "isolation forest")):
            return "anomaly_detection"
        if any(k in low for k in ("time series", "time-series", "arima", "sarima")):
            return "time_series"
        if any(k in low for k in _TASK_KEYWORDS["regression"]):
            return "regression"
        return "classification"
    scores: dict[str, int] = {}
    for task, kws in _TASK_KEYWORDS.items():
        scores[task] = sum(1 for k in kws if k in low)
    best = max(scores, key=lambda t: scores[t])
    if scores[best] == 0:
        return "instruction_qa"
    return best


def _extract_queries(prompt: str, domain: str, task: str) -> list[str]:
    queries: list[str] = []
    if domain != "general":
        queries.append(f"{domain} {task.replace('_', ' ')}")
    queries.append(f"{task.replace('_', ' ')} dataset")
    if domain == "medical":
        queries.append("medical question answering")
    elif domain == "finance":
        queries.append("financial question answering")
    seen: list[str] = []
    for q in queries:
        if q not in seen:
            seen.append(q)
    return seen[:3]


def parse_intent_rules(prompt: str, files: list[str]) -> Intent:
    """Deterministic linguistic fallback — always available, zero dependencies."""
    low = prompt.lower()
    fam, size = _extract_model(prompt)
    zero_training = any(k in low for k in _ZERO_TRAINING_KEYWORDS)
    scratch = any(k in low for k in _SCRATCH_KEYWORDS)
    cloud = any(k in low for k in _CLOUD_KEYWORDS)

    paradigm = "auto"
    if scratch:
        paradigm = "from_scratch"
    elif (cloud or (fam is not None and (size or 0) >= 7)) and (size or 0) >= 7:
        paradigm = "cloud_handoff"

    m = _EPOCHS_RE.search(prompt)
    domain = _extract_domain(prompt)
    task = _extract_task(prompt, files)
    return Intent(
        domain=domain,
        task_type=task,
        paradigm_hint=paradigm,
        target_size_mb=_extract_size_mb(prompt),
        language="en",
        epochs=int(m.group(1)) if m else None,
        search_queries=_extract_queries(prompt, domain, task),
        model_family=fam,
        model_size_b=size,
        zero_training=zero_training,
        source="rules",
    )


# ---------------------------------------------------------------------------
# Qwen 2.5 LLM path (isolated subprocess)
# ---------------------------------------------------------------------------


def _run_llm_subprocess(prompt: str, files: list[str], timeout: int) -> Optional[dict]:
    """Run Qwen 2.5 in a child process; the OS reclaims all its memory on exit."""
    worker = Path(__file__).resolve().parent / "llm_worker.py"
    payload = json.dumps({"prompt": prompt, "files": files, "model": CONTEXT_MODEL})
    try:
        proc = subprocess.run(
            [sys.executable, str(worker)],
            input=payload.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            cwd=str(Path(__file__).resolve().parent.parent.parent),
        )
        out = proc.stdout.decode("utf-8", errors="replace").strip()
        if not out:
            return None
        last = out.splitlines()[-1]
        data = json.loads(last)
        return data if data.get("ok") else None
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None


def _extract_json(text: str) -> Optional[dict]:
    """Pull the first JSON object out of a model response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def match_column_in_prompt(prompt: str, columns: list[str]) -> Optional[str]:
    """Deterministic lookup of an uploaded column explicitly named in the user prompt."""
    if not prompt or not columns:
        return None
    low = prompt.lower()
    # Pass 1: exact word-boundary match (longest column name first)
    for col in sorted(columns, key=len, reverse=True):
        if len(col) <= 1:
            continue
        if re.search(rf"(?<![a-z0-9_]){re.escape(col.lower())}(?![a-z0-9_])", low):
            return col
    # Pass 2: normalized alphanumeric match (e.g. "item purchased" -> "ItemPurchased")
    norm_prompt = _norm_col(prompt)
    for col in sorted(columns, key=len, reverse=True):
        nc = _norm_col(col)
        if len(nc) >= 4 and nc in norm_prompt:
            return col
    return None


def extract_schema_targets(
    prompt: str,
    columns: dict[str, str],
    sample_rows: list[dict],
    nunique_map: dict[str, int],
    row_count: int,
    log=print,
) -> tuple[Optional[str], list[str], Optional[str]]:
    """Use fine-tuned autollm-coder-3b (with deterministic fallback) to identify
    target_column, drop_columns (IDs/leakage), and task_hint from prompt + CSV schema.
    """
    col_names = list(columns.keys())
    col_lower = {c.lower(): c for c in col_names}
    col_norm = {_norm_col(c): c for c in col_names}

    target_col: Optional[str] = None
    drop_cols: list[str] = []
    task_hint: Optional[str] = None

    force_rules = os.environ.get("AUTOMODEL_FORCE_RULES", "0") == "1"
    if not force_rules and not test_mode() and ollama_client.is_ollama_available():
        schema_lines = [
            f"- {c} (type={t}, nunique={nunique_map.get(c, '?')})"
            for c, t in columns.items()
        ]
        sys_msg = (
            "You are AutoLLM Architect. Inspect the user prompt and dataset schema, then respond ONLY with a JSON object:\n"
            '{"target_column": "<exact column name or null>", '
            '"drop_columns": ["<ONLY row IDs/UUIDs to exclude>"], '
            '"task_hint": "classification|regression|clustering|anomaly_detection|time_series"}\n'
            "Rules:\n"
            "- target_column MUST exactly match one of the provided column names (or null for unsupervised clustering/anomaly detection).\n"
            "- If the user explicitly names a column to predict (e.g. ItemPurchased, arr_delay), use that exact column.\n"
            "- drop_columns MUST ONLY contain unique row identifiers (like id, CustomerID, UserID, index) or columns the user explicitly asked to drop.\n"
            "- NEVER put real predictive features (like year, month, dep_delay, distance, air_time, origin, dest, carrier, age, amount) in drop_columns."
        )
        user_msg = (
            f"User prompt: {prompt}\n"
            f"Total rows: {row_count}\n"
            f"Columns:\n" + "\n".join(schema_lines) + "\n"
            f"Sample rows: {json.dumps(sample_rows[:2], default=str)}"
        )
        raw = ollama_client.chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            temperature=0.1,
            num_predict=220,
            timeout=30,
        )
        parsed = ollama_client.extract_json(raw or "")
        if parsed:
            raw_t = parsed.get("target_column")
            if isinstance(raw_t, str) and raw_t.strip():
                cand = col_lower.get(raw_t.strip().lower()) or col_norm.get(_norm_col(raw_t))
                if cand:
                    target_col = cand
            raw_drops = parsed.get("drop_columns") or []
            low_prompt = prompt.lower()
            id_thresh = max(20, int(0.90 * max(row_count, 1)))
            if isinstance(raw_drops, list):
                for dc in raw_drops:
                    if isinstance(dc, str):
                        cand = col_lower.get(dc.strip().lower()) or col_norm.get(_norm_col(dc))
                        if not cand or cand == target_col or cand in drop_cols:
                            continue
                        cl = cand.lower()
                        is_explicit_drop = bool(
                            re.search(rf"\b(?:drop|exclude|remove|ignore|without)\b[^.\n]*\b{re.escape(cl)}\b", low_prompt)
                        )
                        is_id_name = cl in ("id", "uuid", "index", "unnamed: 0", "row_id") or cl.endswith(("_id", "id"))
                        is_high_card_text = columns.get(cand) == "text" and nunique_map.get(cand, 0) >= id_thresh
                        if is_explicit_drop or is_id_name or is_high_card_text:
                            drop_cols.append(cand)
            th = parsed.get("task_hint")
            if isinstance(th, str) and th.strip() in (
                "classification", "regression", "clustering", "anomaly_detection", "time_series"
            ):
                task_hint = th.strip()
            log(f"[schema_grounding] {ollama_client.OLLAMA_MODEL} -> target={target_col} drop={drop_cols} task={task_hint}")

    # Deterministic safety net: explicit column mentioned in prompt overrides fallback
    prompt_match = match_column_in_prompt(prompt, col_names)
    if target_col is None and prompt_match:
        target_col = prompt_match
        log(f"[schema_grounding] matched column in prompt -> target={target_col}")

    # Auto-detect obvious high-cardinality ID columns not chosen as target
    id_threshold = max(20, int(0.95 * max(row_count, 1)))
    for c in col_names:
        if c == target_col or c in drop_cols:
            continue
        cl = c.lower()
        if (cl in ("id", "uuid", "index") or cl.endswith(("id", "_id"))) and nunique_map.get(c, 0) >= id_threshold:
            drop_cols.append(c)

    if target_col in drop_cols:
        drop_cols = [c for c in drop_cols if c != target_col]

    return target_col, drop_cols, task_hint


def parse_intent(prompt: str, files: list[str], log=print) -> Intent:
    """Parse user intent. Tries Ollama (autollm-coder-3b), then Qwen 2.5 subprocess, then rules."""
    force_rules = os.environ.get("AUTOMODEL_FORCE_RULES", "0") == "1"
    if not force_rules:
        # 1. Try fine-tuned local autollm-coder-3b via Ollama first (fast, GPU-backed)
        if not test_mode() and ollama_client.is_ollama_available():
            from .llm_worker import SYSTEM_PROMPT as WORKER_SYS
            user_msg = f"User request: {prompt}\nUploaded files: {', '.join(files) if files else 'none'}"
            resp = ollama_client.chat(
                [{"role": "system", "content": WORKER_SYS}, {"role": "user", "content": user_msg}],
                temperature=0.1,
                num_predict=350,
                timeout=45,
            )
            data = ollama_client.extract_json(resp or "")
            if data:
                try:
                    intent = Intent(**{k: data.get(k) for k in data if k in Intent.model_fields})
                    intent.source = ollama_client.OLLAMA_MODEL
                    rule_size = _extract_size_mb(prompt)
                    if rule_size is not None:
                        intent.target_size_mb = rule_size
                    elif intent.target_size_mb is not None and not _SIZE_RE.search(prompt):
                        intent.target_size_mb = None
                    rule_fam, rule_model_size = _extract_model(prompt)
                    if rule_fam is None and rule_model_size is None:
                        intent.model_family = None
                        intent.model_size_b = None
                    log(f"[intent] {intent.source} parsed: task={intent.task_type} domain={intent.domain} "
                        f"paradigm={intent.paradigm_hint} size_mb={intent.target_size_mb}")
                    return intent
                except Exception as exc:  # noqa: BLE001
                    log(f"[intent] {ollama_client.OLLAMA_MODEL} output invalid ({exc}); falling back")

        # 2. Fallback to isolated Qwen 2.5 subprocess
        timeout = 180 if test_mode() else 300
        log("[intent] Qwen 2.5 context engine: parsing in isolated subprocess...")
        raw = _run_llm_subprocess(prompt, files, timeout=timeout)
        if raw is not None:
            data = _extract_json(raw.get("response", ""))
            if data:
                try:
                    intent = Intent(**{k: data.get(k) for k in data if k in Intent.model_fields})
                    intent.source = "qwen2.5"
                    # Prefer the deterministic rule-based size when the prompt
                    # states an explicit target size (e.g. "under 2GB") — the
                    # LLM may round to decimal MB, but the rule is exact.
                    rule_size = _extract_size_mb(prompt)
                    if rule_size is not None:
                        intent.target_size_mb = rule_size
                    log(f"[intent] Qwen 2.5 parsed: task={intent.task_type} domain={intent.domain} "
                        f"paradigm={intent.paradigm_hint} size_mb={intent.target_size_mb}")
                    return intent
                except Exception as exc:  # noqa: BLE001
                    log(f"[intent] Qwen 2.5 output invalid ({exc}); using rule fallback")
        else:
            log("[intent] Qwen 2.5 unavailable/timed out; using deterministic rule fallback")
    intent = parse_intent_rules(prompt, files)
    log(f"[intent] rule fallback: task={intent.task_type} domain={intent.domain} "
        f"paradigm={intent.paradigm_hint} size_mb={intent.target_size_mb}")
    return intent
