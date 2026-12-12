"""Intelligent Decision Engine — selects the optimal paradigm track.

Decision inputs: Parsed Intent + DatasetProfile + HardwareEstimate.
Tracks:
  1. classical_ml      — tabular CSV with features + target
  2. from_scratch      — 2A pure-code (zero training) / 2B scratch MiniGPT
  3. qwen_lora         — text QA/chat/code/summarization fitting local budget
  4. rag_pipeline      — PDF/document QA assistant
  5. llm_cloud_handoff — 7B+ LLM or is_feasible_local == False
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .analyzer import DatasetProfile
from .hardware_calc import HardwareEstimate, is_feasible_local
from .intent_parser import Intent

TRACKS = ["classical_ml", "from_scratch", "qwen_lora", "rag_pipeline", "llm_cloud_handoff", "autonomous_codegen"]


@dataclass
class Decision:
    track: str
    sub_mode: Optional[str] = None  # "pure_code" | "scratch_slm" for from_scratch
    model_name: Optional[str] = None
    base_model: Optional[str] = None
    reasons: list[str] = field(default_factory=list)
    is_feasible_local: bool = True

    def to_dict(self) -> dict:
        return {
            "track": self.track,
            "sub_mode": self.sub_mode,
            "model_name": self.model_name,
            "base_model": self.base_model,
            "reasons": self.reasons,
            "is_feasible_local": self.is_feasible_local,
        }


def decide(intent: Intent, profile: Optional[DatasetProfile],
           hardware: HardwareEstimate, mode_override: Optional[str] = None,
           log=print) -> Decision:
    """Pick the optimal track from intent + profile + hardware."""
    reasons: list[str] = []

    # ---- Mode override (user explicitly chose a paradigm) -----------------
    override_map = {
        "classical_ml": "classical_ml",
        "from_scratch": "from_scratch",
        "qwen_lora": "qwen_lora",
        "rag": "rag_pipeline",
        "cloud_handoff": "llm_cloud_handoff",
        "autonomous_codegen": "autonomous_codegen",
    }
    if mode_override and mode_override in override_map:
        track = override_map[mode_override]
        reasons.append(f"user mode override: {mode_override}")
        return _finalize(track, intent, profile, hardware, reasons, log)

    # ---- Autonomous Code-Gen: explicit or non-standard tasks (clustering / anomaly / forecasting) ----
    if intent.paradigm_hint == "autonomous_codegen" or intent.task_type in (
        "clustering", "anomaly_detection", "time_series"
    ):
        reasons.append(
            f"autonomous code-gen + self-repair selected for task_type={intent.task_type}"
        )
        return _finalize("autonomous_codegen", intent, profile, hardware, reasons, log)

    # ---- Cloud handoff: user asked for a 7B+ LLM --------------------------
    if intent.model_size_b is not None and intent.model_size_b >= 7:
        reasons.append(f"user requested {intent.model_family or 'LLM'} "
                       f"({intent.model_size_b}B) — exceeds local budget")
        return _finalize("llm_cloud_handoff", intent, profile, hardware, reasons, log)

    # ---- RAG: PDF/document QA ---------------------------------------------
    if profile is not None and profile.schema == "DOCUMENT_PDF":
        reasons.append("uploaded document is a PDF — document QA assistant (RAG)")
        return _finalize("rag_pipeline", intent, profile, hardware, reasons, log)
    if intent.task_type == "rag":
        reasons.append("intent task_type=rag (document QA with citations)")
        return _finalize("rag_pipeline", intent, profile, hardware, reasons, log)

    # ---- Classical ML: tabular data ----------------------------------------
    if profile is not None and profile.schema == "TABULAR_NUMERIC_CATEGORICAL":
        if profile.target_column:
            reasons.append(f"tabular dataset with target column '{profile.target_column}' "
                           f"({profile.row_count} rows) — classical ML is optimal")
            return _finalize("classical_ml", intent, profile, hardware, reasons, log)
        reasons.append("tabular dataset without a clear target — treating as tabular ML")
        return _finalize("classical_ml", intent, profile, hardware, reasons, log)

    # ---- From scratch: explicit request ------------------------------------
    if intent.paradigm_hint == "from_scratch":
        sub = "pure_code" if intent.zero_training else "scratch_slm"
        reasons.append("user explicitly requested from-scratch mode "
                       f"({'zero-training pure code' if sub == 'pure_code' else 'scratch neural SLM'})")
        return _finalize("from_scratch", intent, profile, hardware, reasons, log, sub_mode=sub)

    # ---- Text tasks: Qwen LoRA vs cloud handoff ----------------------------
    if profile is not None and profile.schema in ("INSTRUCTION_QA", "UNSTRUCTURED_CORPUS"):
        # Which base model would we need?
        if intent.target_size_mb is not None:
            # Size constraint: pick the largest Qwen that fits
            if intent.target_size_mb >= 3000:
                base, size_b = "Qwen/Qwen2.5-1.5B-Instruct", 1.5
            else:
                base, size_b = "Qwen/Qwen2.5-0.5B-Instruct", 0.5
        else:
            base, size_b = "Qwen/Qwen2.5-1.5B-Instruct", 1.5
            if hardware.available_ram_gb < 10 and not hardware.cuda_available:
                base, size_b = "Qwen/Qwen2.5-0.5B-Instruct", 0.5

        feasible = is_feasible_local(hardware, size_b)
        if not feasible:
            reasons.append(f"requested SLM ({size_b}B) does not fit local hardware "
                           f"({hardware.available_ram_gb:.1f} GB RAM available) — cloud handoff")
            return _finalize("llm_cloud_handoff", intent, profile, hardware, reasons, log)

        reasons.append(f"text {intent.task_type} task fits local budget — "
                       f"fine-tune {base} with LoRA (r=8, alpha=16)")
        return _finalize("qwen_lora", intent, profile, hardware, reasons, log,
                         base_model=base)

    # ---- No data at all: default to synthetic Qwen LoRA ---------------------
    reasons.append("no dataset provided — will generate synthetic QA data and fine-tune Qwen LoRA")
    base = "Qwen/Qwen2.5-0.5B-Instruct" if (hardware.available_ram_gb < 10 and not hardware.cuda_available) \
        else "Qwen/Qwen2.5-1.5B-Instruct"
    return _finalize("qwen_lora", intent, profile, hardware, reasons, log, base_model=base)


def _finalize(track: str, intent: Intent, profile: Optional[DatasetProfile],
              hardware: HardwareEstimate, reasons: list[str], log,
              sub_mode: Optional[str] = None, base_model: Optional[str] = None) -> Decision:
    model_name = None
    if track == "classical_ml":
        model_name = "AutoML-Tabular (best of LR/Ridge/RF/GBM)"
    elif track == "from_scratch":
        model_name = "PureCodeEngine (TF-IDF/BM25 grounded)" if sub_mode == "pure_code" \
            else "MiniGPT-Scratch (custom BPE + causal transformer)"
    elif track == "qwen_lora":
        model_name = f"Qwen2.5-LoRA (r=8, alpha=16)"
    elif track == "rag_pipeline":
        model_name = "Qwen2.5-RAG (BM25 + local embeddings, cited)"
    elif track == "llm_cloud_handoff":
        model_name = f"{intent.model_family or 'LLM'}-{int(intent.model_size_b or 8)}B QLoRA (cloud GPU)"
    elif track == "autonomous_codegen":
        from .ollama_client import OLLAMA_MODEL
        model_name = f"Autonomous Code-Gen ({OLLAMA_MODEL} + Self-Repair)"

    feasible = True
    if track == "llm_cloud_handoff":
        feasible = False
        reasons.append("hardware gate: is_feasible_local=False — generating cloud-GPU handoff bundle")
    elif base_model:
        size_b = 1.5 if "1.5B" in base_model else 0.5
        feasible = is_feasible_local(hardware, size_b)

    decision = Decision(
        track=track,
        sub_mode=sub_mode,
        model_name=model_name,
        base_model=base_model,
        reasons=reasons,
        is_feasible_local=feasible,
    )
    log(f"[decision] track={track} sub_mode={sub_mode} model={model_name} "
        f"feasible_local={feasible}")
    for r in reasons:
        log(f"[decision]   - {r}")
    return decision
