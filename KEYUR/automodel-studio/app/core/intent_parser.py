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

TASK_TYPES = [
    "classification", "regression", "instruction_qa", "chat",
    "summarization", "code", "rag",
]

PARADIGMS = [
    "auto", "classical_ml", "from_scratch", "qwen_lora", "rag", "cloud_handoff",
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
    source: str = "rules"  # "qwen2.5" | "rules"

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


def parse_intent(prompt: str, files: list[str], log=print) -> Intent:
    """Parse user intent. Tries Qwen 2.5 (subprocess) first, falls back to rules."""
    force_rules = os.environ.get("AUTOMODEL_FORCE_RULES", "0") == "1"
    if not force_rules:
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
