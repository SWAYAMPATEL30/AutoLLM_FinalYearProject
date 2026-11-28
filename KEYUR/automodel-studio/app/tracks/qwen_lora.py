"""Track 3 — Fine-Tuned SLM (Qwen 2.5 + PEFT LoRA).

Fine-tunes Qwen/Qwen2.5-1.5B-Instruct (or 0.5B-Instruct on low-RAM CPU)
using PEFT LoRA (r=8, alpha=16, q_proj, v_proj) with real epoch loss
tracking, prompt-loss masking (-100 on prompt tokens), early stopping,
and adapter_model.safetensors export.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class LoRAResult:
    base_model: str = ""
    adapter_path: str = ""
    tokenizer_path: str = ""
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_val_loss: float = 0.0
    early_stopped: bool = False
    epochs_run: int = 0
    steps: int = 0
    lora_config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    sample_response: str = ""


def _load_qa_records(profile) -> list[dict]:
    """Load QA records from the profile's cleaned data."""
    records: list[dict] = []
    path = profile.cleaned_path or profile.path
    if not path:
        return records
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
        records = df.to_dict("records")
    # Normalize to instruction/input/output
    norm = []
    for rec in records:
        inst = rec.get("instruction") or rec.get("question") or rec.get("prompt") or ""
        inp = rec.get("input") or rec.get("context") or ""
        out = rec.get("output") or rec.get("answer") or rec.get("response") or rec.get("completion") or ""
        inst, out = str(inst).strip(), str(out).strip()
        if inst and out:
            norm.append({"instruction": inst, "input": str(inp).strip(), "output": out})
    return norm


def _tokenize_sft(tokenizer, record: dict, max_len: int) -> Optional[dict]:
    """Tokenize one SFT example with prompt-loss masking (-100 on prompt)."""
    messages = [
        {"role": "system", "content": "You are a helpful, precise assistant. Answer the user's question concisely and accurately."},
        {"role": "user", "content": record["instruction"] + (f"\n\nContext: {record['input']}" if record.get("input") else "")},
        {"role": "assistant", "content": record["output"]},
    ]
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_msgs = messages[:2]
    prompt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    if len(labels) < len(full_ids):
        labels = labels + [-100] * (len(full_ids) - len(labels))
    if sum(1 for l in labels if l != -100) == 0:
        return None  # nothing to learn from this example
    return {"input_ids": full_ids, "labels": labels}


def run(job_dir: Path, profile, intent, hardware, base_model: Optional[str] = None,
        log=print) -> LoRAResult:
    """Execute the Qwen LoRA fine-tuning track."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..core.config import LORA_ALPHA, LORA_R, LORA_TARGETS, lora_epochs, max_seq_len, test_mode

    job_dir = Path(job_dir)
    t0 = time.time()
    result = LoRAResult()

    # ---- Model selection ----------------------------------------------------
    if base_model is None:
        base_model = "Qwen/Qwen2.5-1.5B-Instruct"
    if test_mode() and "1.5B" in base_model:
        base_model = "Qwen/Qwen2.5-0.5B-Instruct"
        log(f"[qwen_lora] test mode: using {base_model}")
    result.base_model = base_model
    log(f"[qwen_lora] loading {base_model} (fp32, CPU)...")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
    model.config.use_cache = False

    # ---- LoRA config ----------------------------------------------------------
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    result.lora_config = {"r": LORA_R, "alpha": LORA_ALPHA, "targets": LORA_TARGETS,
                          "dropout": 0.05}
    model.print_trainable_parameters()

    # ---- Data -----------------------------------------------------------------
    records = _load_qa_records(profile) if profile is not None else []
    if len(records) < 30:
        from ..core.data_sources import generate_synthetic_qa
        path = generate_synthetic_qa(intent.domain, 150, job_dir, log)
        records = _load_qa_records_from(path)
        log(f"[qwen_lora] augmented with synthetic data: {len(records)} records")
    log(f"[qwen_lora] SFT records: {len(records)}")

    max_len = max_seq_len()
    if test_mode():
        max_len = min(max_len, 256)
    examples = []
    for rec in records:
        ex = _tokenize_sft(tokenizer, rec, max_len)
        if ex is not None:
            examples.append(ex)
    log(f"[qwen_lora] tokenized {len(examples)} examples (max_len={max_len})")

    # Split train/val (profile splits already exist; use 90/10 of tokenized)
    n_val = max(1, len(examples) // 10)
    val_ex, train_ex = examples[:n_val], examples[n_val:]

    # ---- Collate with padding ---------------------------------------------------
    def collate(batch: list[dict]) -> dict:
        max_t = max(len(e["input_ids"]) for e in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, labels, attn = [], [], []
        for e in batch:
            pad_n = max_t - len(e["input_ids"])
            input_ids.append(e["input_ids"] + [pad_id] * pad_n)
            labels.append(e["labels"] + [-100] * pad_n)
            attn.append([1] * len(e["input_ids"]) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

    # ---- Training loop -----------------------------------------------------------
    epochs = lora_epochs()
    bs = 2 if test_mode() else max(1, hardware.recommended_batch_size)
    grad_accum = 2
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)

    best_val = float("inf")
    patience, bad_epochs = 2, 0
    global_step = 0
    max_steps = 40 if test_mode() else 400

    for epoch in range(epochs):
        model.train()
        epoch_loss, epoch_n = 0.0, 0
        order = torch.randperm(len(train_ex))
        optimizer.zero_grad()
        for i in range(0, len(train_ex), bs):
            if global_step >= max_steps:
                break
            batch = collate([train_ex[j] for j in order[i:i + bs]])
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            epoch_loss += out.loss.item() * len(batch)
            epoch_n += len(batch)
            global_step += 1
            if global_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad()
        train_loss = epoch_loss / max(epoch_n, 1)
        result.train_loss.append(round(train_loss, 4))

        # Validation
        model.eval()
        val_loss, val_n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_ex), bs):
                batch = collate([val_ex[j] for j in range(i, min(i + bs, len(val_ex)))])
                out = model(**batch)
                val_loss += out.loss.item() * len(batch)
                val_n += len(batch)
        val_loss = val_loss / max(val_n, 1)
        result.val_loss.append(round(val_loss, 4))
        result.epochs_run = epoch + 1
        result.steps = global_step
        log(f"[qwen_lora] epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} step={global_step}")

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            bad_epochs = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                result.early_stopped = True
                log(f"[qwen_lora] early stopping at epoch {epoch + 1} (best val={best_val:.4f})")
                break

    result.best_val_loss = round(best_val, 4)
    model.load_state_dict(best_state)

    # ---- Save adapter + tokenizer -------------------------------------------------
    artifacts = job_dir / "artifacts"
    (artifacts / "adapter").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(artifacts / "adapter"))  # -> adapter_model.safetensors
    tokenizer.save_pretrained(str(artifacts / "tokenizer"))
    result.adapter_path = str(artifacts / "adapter")
    result.tokenizer_path = str(artifacts / "tokenizer")
    log(f"[qwen_lora] adapter saved -> {result.adapter_path}")

    # ---- Sample generation -----------------------------------------------------------
    model.eval()
    sample_rec = records[0]
    messages = [
        {"role": "system", "content": "You are a helpful, precise assistant."},
        {"role": "user", "content": sample_rec["instruction"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=128, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
    result.sample_response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True).strip()
    log(f"[qwen_lora] sample Q: {sample_rec['instruction'][:80]}")
    log(f"[qwen_lora] sample A: {result.sample_response[:150]}")

    result.metrics = {
        "final_train_loss": result.train_loss[-1] if result.train_loss else 0.0,
        "best_val_loss": result.best_val_loss,
        "epochs_run": result.epochs_run,
        "steps": result.steps,
        "early_stopped": result.early_stopped,
        "training_seconds": round(time.time() - t0, 1),
        "base_model": base_model,
    }
    log(f"[qwen_lora] done in {time.time() - t0:.1f}s — best_val_loss={result.best_val_loss}")
    return result


def _load_qa_records_from(path: Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    norm = []
    for rec in records:
        inst = str(rec.get("instruction", "")).strip()
        out = str(rec.get("output", "")).strip()
        if inst and out:
            norm.append({"instruction": inst, "input": str(rec.get("input", "")).strip(), "output": out})
    return norm
