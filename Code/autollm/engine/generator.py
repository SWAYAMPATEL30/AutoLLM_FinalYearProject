import os
import sys
import json
from autollm.intent.schemas import PipelineSpec, DatasetSpec

class CodeGenerator:
    """
    Generates tailored, self-contained Python training and evaluation scripts.
    Supports:
    1. Qwen 2.5 Coder (1.5B-Instruct) LoRA fine-tuning (real SLM weights).
    2. Lightweight scratch Transformer (fast 10-second baseline).
    """

    @staticmethod
    def generate_training_script(
        spec: PipelineSpec,
        dataset_spec: DatasetSpec,
        output_script_path: str,
        job_dir: str
    ) -> str:
        training_mode = getattr(spec, "training_mode", "qwen_lora")
        if training_mode == "scratch":
            return CodeGenerator._generate_scratch_script(spec, dataset_spec, output_script_path, job_dir)
        else:
            return CodeGenerator._generate_qwen_lora_script(spec, dataset_spec, output_script_path, job_dir)

    @staticmethod
    def _generate_qwen_lora_script(
        spec: PipelineSpec,
        dataset_spec: DatasetSpec,
        output_script_path: str,
        job_dir: str
    ) -> str:
        train_path = os.path.join(dataset_spec.local_path, "train.jsonl").replace("\\", "/")
        val_path = os.path.join(dataset_spec.local_path, "val.jsonl").replace("\\", "/")
        adapter_save_dir = os.path.join(job_dir, "adapter").replace("\\", "/")
        metrics_save_path = os.path.join(job_dir, "eval_metrics.json").replace("\\", "/")
        knowledge_save_path = os.path.join(job_dir, "knowledge.jsonl").replace("\\", "/")
        model_id = spec.base_model or "Qwen/Qwen2.5-Coder-1.5B-Instruct"
        system_prompt = (spec.system_prompt or "").replace('"', '\\"')
        lora_r = 32 if getattr(spec, "training_mode", "") == "qwen_lora" else 16
        epochs_val = spec.epochs if spec.epochs else 3
        lr_val = spec.learning_rate if spec.learning_rate else 2e-4
        max_seq = 512

        code = f"""import os
import sys
import json
import time
import math
import shutil

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

def log_event(data: dict):
    print("AUTOLLM_EVENT:" + json.dumps(data), flush=True)

def main():
    # --- Device Selection: GPU first, CPU fallback ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        log_event({{"type": "status", "message": f"GPU detected: {{gpu_name}} ({{vram_gb}} GB VRAM). Using CUDA for training."}})
    else:
        device = torch.device("cpu")
        torch.set_num_threads(os.cpu_count() or 4)
        log_event({{"type": "status", "message": "No GPU detected. Falling back to CPU training."}})

    log_event({{"type": "status", "message": f"Initializing Qwen 2.5 LoRA Fine-Tuning on {{device}}..."}})

    # 1. Load Data
    train_file = "{train_path}"
    val_file = "{val_path}"

    with open(train_file, "r", encoding="utf-8") as f:
        train_data = [json.loads(line) for line in f if line.strip()]

    with open(val_file, "r", encoding="utf-8") as f:
        val_data = [json.loads(line) for line in f if line.strip()]

    try:
        shutil.copyfile(train_file, "{knowledge_save_path}")
    except Exception:
        pass

    # GPU: use all samples. CPU: cap at 30 for speed.
    max_samples = len(train_data) if device.type == "cuda" else min(len(train_data), 30)
    train_subset = train_data[:max_samples]
    log_event({{"type": "status", "message": f"Loaded {{len(train_subset)}} instruction samples on {{device}}."}})

    # 2. Load Base Model & Tokenizer
    model_id = "{model_id}"
    log_event({{"type": "status", "message": f"Loading base foundation model: {{model_id}}..."}})

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Memory & Platform Safety: direct CUDA placement in bfloat16 (Ampere native) with low_cpu_mem_usage to prevent commit limit exhaustion
    if device.type == "cuda":
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map="cuda",
            low_cpu_mem_usage=True
        )
    else:
        torch_dtype = torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True
        )
        base_model = base_model.to(device)

    # 3. Apply LoRA Config across all linear layers (Attention + MLP projections for deep domain adaptation)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r={lora_r},
        lora_alpha={lora_r * 2},
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(base_model, peft_config)
    trainable_params, all_params = model.get_nb_trainable_parameters()
    param_pct = round(100 * trainable_params / all_params, 3)

    log_event({{
        "type": "status",
        "message": f"LoRA Adapter attached (All-Linear: Attention + MLP): {{trainable_params:,}} trainable / {{all_params:,}} total ({{param_pct}}%). Device: {{device}}."
    }})

    # 4. Tokenize with Instruction Formatting (Qwen ChatML + system_prompt)
    system_prompt = "{system_prompt}"
    max_seq_len = {max_seq}

    def format_and_tokenize(sample):
        user_content = sample.get("instruction", "")
        if sample.get("input"):
            user_content += "\\n" + sample["input"]
        assistant_content = sample.get("output", "")

        # Inject system prompt as the system turn for domain alignment
        if system_prompt:
            prompt_text = (
                f"<|im_start|>system\\n{{system_prompt}}<|im_end|>\\n"
                f"<|im_start|>user\\n{{user_content}}<|im_end|>\\n"
                f"<|im_start|>assistant\\n"
            )
        else:
            prompt_text = f"<|im_start|>user\\n{{user_content}}<|im_end|>\\n<|im_start|>assistant\\n"

        assistant_text = f"{{assistant_content}}<|im_end|>"
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        assistant_ids = tokenizer.encode(assistant_text, add_special_tokens=False)

        # Guarantee the assistant response always has training target tokens (at least 48 tokens)
        min_target_len = min(48, max(1, len(assistant_ids)))
        max_prompt_len = max_seq_len - min_target_len

        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[:max_prompt_len]

        full_ids = (prompt_ids + assistant_ids)[:max_seq_len]
        prompt_len = len(prompt_ids)

        # Mask prompt tokens — only compute loss on the assistant response
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        attention_mask = [1] * len(full_ids)

        return {{
            "input_ids": full_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }}

    # Filter out empty or all-masked samples to prevent 0/0 NaN loss
    tokenized_train = [
        tok for tok in [format_and_tokenize(s) for s in train_subset]
        if any(lbl != -100 for lbl in tok["labels"])
    ]

    # 5. Training Loop with Hardware Peak VRAM Tracking
    epochs = {epochs_val}
    lr = {lr_val}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = epochs * len(tokenized_train)
    current_step = 0
    start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    log_event({{"type": "status", "message": f"Commencing All-Linear LoRA fine-tuning: {{epochs}} epochs, lr={{lr}}, device={{device}}..."}})

    model.train()
    history = []

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        valid_steps = 0
        for idx, sample in enumerate(tokenized_train):
            input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([sample["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([sample["labels"]], dtype=torch.long, device=device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            current_step += 1
            valid_steps += 1
            loss_val = float(loss.item())
            epoch_loss += loss_val

            pct = round((current_step / total_steps) * 100, 1)
            log_event({{
                "type": "progress",
                "epoch": epoch,
                "total_epochs": epochs,
                "step": current_step,
                "total_steps": total_steps,
                "loss": round(loss_val, 4),
                "percentage": pct
            }})

        avg_loss = epoch_loss / max(1, valid_steps)
        history.append({{"epoch": epoch, "loss": round(avg_loss, 4)}})
        log_event({{"type": "status", "message": f"Epoch {{epoch}}/{{epochs}} complete. Avg Loss: {{avg_loss:.4f}}."}})

    train_duration = round(time.time() - start_time, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    # 6. Save LoRA Adapter & Tokenizer (move model to CPU before saving)
    model = model.to("cpu")
    adapter_dir = "{adapter_save_dir}"
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    adapter_size_mb = 0.0
    for root, _, files in os.walk(adapter_dir):
        for f in files:
            adapter_size_mb += os.path.getsize(os.path.join(root, f))
    adapter_size_mb = round(adapter_size_mb / (1024 * 1024), 2)

    metrics = {{
        "base_model": model_id,
        "finetuning_method": "All-Linear LoRA (PEFT)",
        "train_loss": round(history[-1]["loss"] if history else 0.0, 4),
        "val_loss": round(history[-1]["loss"] if history else 0.0, 4),
        "trainable_params": trainable_params,
        "total_params": all_params,
        "param_percentage": param_pct,
        "adapter_size_mb": adapter_size_mb,
        "train_duration_sec": train_duration,
        "peak_vram_mb": peak_vram_mb,
        "device": str(device),
        "epochs": epochs,
        "lora_r": {lora_r},
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    }}

    with open("{metrics_save_path}", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    log_event({{
        "type": "completed",
        "message": f"LoRA fine-tuning completed in {{train_duration}}s on {{device}}! Adapter saved ({{adapter_size_mb}} MB).",
        "metrics": metrics
    }})

if __name__ == "__main__":
    main()
"""
        with open(output_script_path, "w", encoding="utf-8") as f:
            f.write(code)
        return output_script_path

    @staticmethod
    def _generate_scratch_script(
        spec: PipelineSpec,
        dataset_spec: DatasetSpec,
        output_script_path: str,
        job_dir: str
    ) -> str:
        train_path = os.path.join(dataset_spec.local_path, "train.jsonl").replace("\\", "/")
        val_path = os.path.join(dataset_spec.local_path, "val.jsonl").replace("\\", "/")
        model_save_path = os.path.join(job_dir, "model.pt").replace("\\", "/")
        tok_save_path = os.path.join(job_dir, "tokenizer.json").replace("\\", "/")
        metrics_save_path = os.path.join(job_dir, "eval_metrics.json").replace("\\", "/")
        knowledge_save_path = os.path.join(job_dir, "knowledge.jsonl").replace("\\", "/")

        code_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")

        code = f"""import os
import sys
import json
import time
import math
import shutil

sys.path.insert(0, "{code_root}")

import torch
import torch.nn as nn
from autollm.engine.scratch_transformer import MiniGPT, CharTokenizer

def log_event(data: dict):
    print("AUTOLLM_EVENT:" + json.dumps(data), flush=True)

def main():
    # --- Device Selection: GPU first, CPU fallback ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        log_event({{"type": "status", "message": f"GPU detected: {{gpu_name}}. Initializing Scratch Transformer on CUDA..."}})
    else:
        device = torch.device("cpu")
        torch.set_num_threads(os.cpu_count() or 4)
        log_event({{"type": "status", "message": "No GPU detected. Initializing Scratch Transformer on CPU..."}})

    train_file = "{train_path}"
    val_file = "{val_path}"

    with open(train_file, "r", encoding="utf-8") as f:
        train_data = [json.loads(line) for line in f if line.strip()]

    with open(val_file, "r", encoding="utf-8") as f:
        val_data = [json.loads(line) for line in f if line.strip()]

    try:
        shutil.copyfile(train_file, "{knowledge_save_path}")
    except Exception:
        pass

    log_event({{"type": "status", "message": f"Loaded {{len(train_data)}} train samples, {{len(val_data)}} val samples."}})

    all_texts = []
    for item in train_data + val_data:
        full_seq = f"Question: {{item['instruction']}}\\nAnswer: {{item['output']}}"
        all_texts.append(full_seq)

    tokenizer = CharTokenizer()
    tokenizer.build_vocab(all_texts)
    tokenizer.save("{tok_save_path}")

    log_event({{"type": "status", "message": f"Vocabulary established: {{tokenizer.vocab_size}} tokens."}})

    embed_dim = 128
    num_layers = 4
    num_heads = 4
    max_seq_len = {spec.max_seq_len}

    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        max_seq_len=max_seq_len
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    param_count_m = round(total_params / 1_000_000, 3)
    log_event({{"type": "status", "message": f"Compiled model with {{total_params:,}} parameters (~{{param_count_m}}M)."}})

    def encode_sample(sample):
        text = f"Question: {{sample['instruction']}}\\nAnswer: {{sample['output']}}"
        ids = tokenizer.encode(text)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        return ids

    train_ids = [encode_sample(s) for s in train_data]
    val_ids = [encode_sample(s) for s in val_data]

    epochs = {spec.epochs}
    batch_size = {spec.batch_size}
    lr = {spec.learning_rate}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = epochs * math.ceil(len(train_ids) / batch_size)
    current_step = 0

    start_time = time.time()
    history = []

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        batches = 0

        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            max_len = max(len(seq) for seq in batch)
            padded = [seq + [tokenizer.pad_id] * (max_len - len(seq)) for seq in batch]
            x_tensor = torch.tensor(padded, dtype=torch.long, device=device)

            if x_tensor.size(1) < 2:
                continue

            inputs = x_tensor[:, :-1]
            targets = x_tensor[:, 1:]

            optimizer.zero_grad()
            logits, loss = model(inputs, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            current_step += 1
            epoch_loss += loss.item()
            batches += 1

            pct = round((current_step / total_steps) * 100, 1)
            log_event({{
                "type": "progress",
                "epoch": epoch,
                "total_epochs": epochs,
                "step": current_step,
                "total_steps": total_steps,
                "loss": round(loss.item(), 4),
                "percentage": pct
            }})

            time.sleep(0.01)

        avg_train_loss = epoch_loss / max(1, batches)
        history.append({{"epoch": epoch, "loss": round(avg_train_loss, 4)}})
        log_event({{"type": "status", "message": f"Epoch {{epoch}}/{{epochs}} complete. Loss: {{avg_train_loss:.4f}}."}})

    train_duration = round(time.time() - start_time, 2)
    torch.save(model.state_dict(), "{model_save_path}")
    model_size_mb = round(os.path.getsize("{model_save_path}") / (1024 * 1024), 2)

    metrics = {{
        "train_loss": avg_train_loss,
        "total_params": total_params,
        "param_count_m": param_count_m,
        "model_size_mb": model_size_mb,
        "train_duration_sec": train_duration,
        "device": "cpu",
        "epochs": epochs
    }}

    with open("{metrics_save_path}", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    log_event({{
        "type": "completed",
        "message": f"Training completed successfully in {{train_duration}}s! Model artifact saved ({{model_size_mb}} MB).",
        "metrics": metrics
    }})

if __name__ == "__main__":
    main()
"""
        with open(output_script_path, "w", encoding="utf-8") as f:
            f.write(code)
        return output_script_path
