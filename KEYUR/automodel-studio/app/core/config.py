"""Central configuration for AutoModel Studio."""
from __future__ import annotations

import os
from pathlib import Path

# Project root (the directory containing app/, jobs/, tests/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Job workspace: jobs/<job_id>/ holds data, artifacts, export/
JOBS_DIR = Path(os.environ.get("AUTOMODEL_JOBS_DIR", PROJECT_ROOT / "jobs"))
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# SQLite job registry (survives restarts)
DB_PATH = Path(os.environ.get("AUTOMODEL_DB", PROJECT_ROOT / "jobs.db"))

# Hugging Face cache
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))

# Model registry (local-first)
QWEN_05B = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_15B = "Qwen/Qwen2.5-1.5B-Instruct"
RERANKER = "BAAI/bge-reranker-base"

# Context-engine (intent parser) model — small, runs in isolated subprocess
CONTEXT_MODEL = os.environ.get("AUTOMODEL_CONTEXT_MODEL", QWEN_15B)

# LoRA fine-tune defaults
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGETS = ["q_proj", "v_proj"]

# Pipeline stage names (6 stages, shown in the Web Studio stepper)
STAGES = [
    "intent",        # 1. Context Understanding (Qwen 2.5)
    "hardware",      # 2. Hardware Feasibility Gate
    "data",          # 3. Dataset Acquisition + Deep Profiling
    "decision",      # 4. Intelligent Decision Engine
    "train",         # 5. Multi-Paradigm Execution
    "package",       # 6. Evaluation, Packaging & Dockerization
]

# Test-mode knobs (used by the pytest suite to keep E2E runs fast)
def test_mode() -> bool:
    return os.environ.get("AUTOMODEL_TEST", "0") == "1"

def max_epochs() -> int:
    return int(os.environ.get("AUTOMODEL_MAX_EPOCHS", "3"))

def max_train_steps() -> int:
    return int(os.environ.get("AUTOMODEL_MAX_STEPS", "200"))

def max_seq_len() -> int:
    return int(os.environ.get("AUTOMODEL_MAX_SEQ_LEN", "512"))

def lora_epochs() -> int:
    return int(os.environ.get("AUTOMODEL_LORA_EPOCHS", "2"))

def scratch_epochs() -> int:
    return int(os.environ.get("AUTOMODEL_SCRATCH_EPOCHS", "2"))

def scratch_vocab() -> int:
    return int(os.environ.get("AUTOMODEL_SCRATCH_VOCAB", "4096"))

def scratch_max_steps() -> int:
    return int(os.environ.get("AUTOMODEL_SCRATCH_STEPS", "300"))

def hf_search_enabled() -> bool:
    return os.environ.get("AUTOMODEL_HF_SEARCH", "1") == "1"

def docker_build_enabled() -> bool:
    return os.environ.get("AUTOMODEL_DOCKER_BUILD", "1") == "1"
