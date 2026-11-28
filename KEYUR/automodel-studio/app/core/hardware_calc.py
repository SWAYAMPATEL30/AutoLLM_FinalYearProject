"""Hardware Feasibility Gate — live CPU/RAM/GPU inspection + memory budgets.

Computes safe memory budgets, batch size, precision (BF16/FP16/FP32/INT8),
and whether a requested model fits locally (is_feasible_local).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import psutil


@dataclass
class HardwareEstimate:
    cpu_cores: int
    cpu_physical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    cuda_available: bool
    gpu_name: Optional[str]
    gpu_vram_gb: Optional[float]
    device: str  # "cpu" | "cuda"
    precision: str  # "fp32" | "fp16" | "bf16" | "int8"
    safe_train_ram_gb: float
    safe_infer_ram_gb: float
    recommended_batch_size: int
    notes: list[str] = field(default_factory=list)

    def model_fits_local(self, model_size_b: float, extra_overhead_b: float = 1.0) -> bool:
        """Can a model of `model_size_b` billion params (fp32) fit in available RAM/VRAM?"""
        fp32_gb = model_size_b * 4.0 + extra_overhead_b
        if self.cuda_available and self.gpu_vram_gb is not None:
            # fp16 on GPU halves the weight footprint
            return (model_size_b * 2.0 + extra_overhead_b) <= self.gpu_vram_gb
        return fp32_gb <= self.available_ram_gb

    def to_dict(self) -> dict:
        return {
            "cpu_cores": self.cpu_cores,
            "cpu_physical_cores": self.cpu_physical_cores,
            "total_ram_gb": round(self.total_ram_gb, 2),
            "available_ram_gb": round(self.available_ram_gb, 2),
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "gpu_vram_gb": round(self.gpu_vram_gb, 2) if self.gpu_vram_gb else None,
            "device": self.device,
            "precision": self.precision,
            "safe_train_ram_gb": round(self.safe_train_ram_gb, 2),
            "safe_infer_ram_gb": round(self.safe_infer_ram_gb, 2),
            "recommended_batch_size": self.recommended_batch_size,
            "notes": self.notes,
        }


def _cuda_info() -> tuple[bool, Optional[str], Optional[float]]:
    try:
        import torch
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            vram_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
            return True, name, vram_gb
    except Exception:  # noqa: BLE001
        pass
    return False, None, None


def estimate_hardware(log=print) -> HardwareEstimate:
    """Inspect live hardware and compute safe budgets."""
    cpu_cores = os.cpu_count() or 1
    try:
        cpu_physical = psutil.cpu_count(logical=False) or cpu_cores
    except Exception:  # noqa: BLE001
        cpu_physical = cpu_cores

    vm = psutil.virtual_memory()
    total_ram_gb = vm.total / (1024 ** 3)
    available_ram_gb = vm.available / (1024 ** 3)

    cuda_available, gpu_name, gpu_vram_gb = _cuda_info()
    device = "cuda" if cuda_available else "cpu"

    # Precision choice
    if cuda_available:
        try:
            import torch
            if torch.cuda.is_bf16_supported():
                precision = "bf16"
            else:
                precision = "fp16"
        except Exception:  # noqa: BLE001
            precision = "fp16"
    else:
        precision = "fp32"

    # Safe budgets: leave headroom for OS + data + activations.
    if cuda_available:
        safe_train = (gpu_vram_gb or 0) * 0.8
        safe_infer = (gpu_vram_gb or 0) * 0.6
    else:
        safe_train = max(available_ram_gb * 0.55, 2.0)
        safe_infer = max(available_ram_gb * 0.45, 1.5)

    # Batch size heuristic for SLM training (CPU fp32): ~2GB per 1B params
    # of weights+optimizer state (AdamW ~2x weights) + activations.
    if cuda_available:
        batch = 4
    else:
        batch = 1
        if safe_train >= 12:
            batch = 2
        if safe_train >= 24:
            batch = 4

    notes = [
        f"CPU: {cpu_cores} logical / {cpu_physical} physical cores",
        f"RAM: {total_ram_gb:.1f} GB total, {available_ram_gb:.1f} GB available",
    ]
    if cuda_available:
        notes.append(f"GPU: {gpu_name} ({gpu_vram_gb:.1f} GB VRAM) — precision {precision}")
    else:
        notes.append("No CUDA GPU detected — CPU-only training (fp32)")

    est = HardwareEstimate(
        cpu_cores=cpu_cores,
        cpu_physical_cores=cpu_physical,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        device=device,
        precision=precision,
        safe_train_ram_gb=safe_train,
        safe_infer_ram_gb=safe_infer,
        recommended_batch_size=batch,
        notes=notes,
    )
    for note in notes:
        log(f"[hardware] {note}")
    return est


def is_feasible_local(est: HardwareEstimate, model_size_b: float) -> bool:
    """Whether a model of the given size fits on this machine."""
    return est.model_fits_local(model_size_b)


def choose_qwen_variant(est: HardwareEstimate) -> str:
    """Pick 0.5B (low RAM/CPU) vs 1.5B for local Qwen workloads."""
    from .config import QWEN_05B, QWEN_15B
    if est.cuda_available and (est.gpu_vram_gb or 0) >= 6:
        return QWEN_15B
    if est.available_ram_gb >= 10:
        return QWEN_15B
    return QWEN_05B
