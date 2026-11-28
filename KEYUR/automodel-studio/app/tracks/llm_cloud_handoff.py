"""Track 5 — Large LLM Cloud-GPU Handoff.

When the user asks for a 7B-70B model (Llama-3-8B, Mistral-7B, ...) OR the
HardwareEstimator flags is_feasible_local = False, this track does NOT crash.
It curates & cleans the dataset locally, then compiles:
  - recipe.yaml
  - train_qlora.py  (4-bit QLoRA with bitsandbytes + peft + trl)
  - colab_train.ipynb  (ready-to-run Google Colab / Kaggle notebook)
  - GPU_LAUNCH.md  (step-by-step GPU launch instructions)
all inside the export .zip.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

# Map intent model family -> canonical HF repo id
_MODEL_REPOS = {
    "llama-3": "meta-llama/Llama-3.1-{size}B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen2.5": "Qwen/Qwen2.5-{size}B-Instruct",
    "generic": "meta-llama/Llama-3.1-{size}B-Instruct",
}


@dataclass
class CloudHandoffResult:
    model_repo: str = ""
    model_size_b: float = 0.0
    recipe_path: str = ""
    train_script_path: str = ""
    notebook_path: str = ""
    launch_doc_path: str = ""
    dataset_path: str = ""
    dataset_rows: int = 0
    metrics: dict = field(default_factory=dict)


def _resolve_repo(intent) -> tuple[str, float]:
    fam = intent.model_family or "generic"
    size = intent.model_size_b or 8.0
    size_str = str(int(size)) if float(size).is_integer() else str(size)
    template = _MODEL_REPOS.get(fam, _MODEL_REPOS["generic"])
    repo = template.replace("{size}", size_str)
    return repo, size


def _curate_dataset(job_dir: Path, profile, intent, log=print) -> tuple[Path, int]:
    """Curate & clean the dataset locally for cloud training."""
    # Write to the job root (not data/) so the handoff bundle + verification
    # find it at jobs/<job_id>/cloud_train.jsonl.
    out = job_dir / "cloud_train.jsonl"

    records: list[dict] = []
    if profile is not None:
        path = profile.cleaned_path or profile.path
        if path and Path(path).suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        elif path and Path(path).suffix == ".csv":
            df = pd.read_csv(path)
            records = df.to_dict("records")

    # Normalize to alpaca format
    norm = []
    for rec in records:
        inst = str(rec.get("instruction") or rec.get("question") or rec.get("prompt") or "").strip()
        inp = str(rec.get("input") or rec.get("context") or "").strip()
        outp = str(rec.get("output") or rec.get("answer") or rec.get("response") or
                   rec.get("completion") or "").strip()
        if inst and outp:
            norm.append({"instruction": inst, "input": inp, "output": outp})

    if len(norm) < 50:
        from ..core.data_sources import generate_synthetic_qa
        path = generate_synthetic_qa(intent.domain, 200, job_dir, log)
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    norm.append({"instruction": rec["instruction"], "input": rec.get("input", ""),
                                 "output": rec["output"]})
        log(f"[cloud] augmented dataset to {len(norm)} rows for cloud training")

    with out.open("w", encoding="utf-8") as fh:
        for r in norm:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"[cloud] curated dataset: {len(norm)} rows -> {out.name}")
    return out, len(norm)


def _write_recipe(job_dir: Path, repo: str, size_b: float, intent, dataset_path: Path,
                  rows: int) -> Path:
    recipe = {
        "job": "automodel-cloud-qlora",
        "model": {
            "repo_id": repo,
            "size_b": size_b,
            "quantization": "bitsandbytes 4-bit (NF4)",
            "dtype": "bfloat16",
        },
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "data": {
            "path": str(dataset_path),
            "rows": rows,
            "format": "alpaca (instruction/input/output)",
            "max_seq_length": 1024,
        },
        "training": {
            "method": "SFT (trl SFTTrainer)",
            "epochs": 3,
            "batch_size": 4,
            "gradient_accumulation": 4,
            "learning_rate": 2e-5,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.03,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "logging_steps": 10,
            "save_strategy": "epoch",
            "fp16": False,
            "bf16": True,
        },
        "hardware": {
            "min_vram_gb": 16,
            "recommended": "1x A10G (24GB) or 1x T4 (16GB) for 7-8B; 1x A100 (40GB) for 13-70B",
        },
        "intent": {
            "domain": intent.domain,
            "task_type": intent.task_type,
        },
    }
    path = job_dir / "recipe.yaml"
    path.write_text(_to_yaml(recipe), encoding="utf-8")
    return path


def _to_yaml(obj, indent: int = 0) -> str:
    """Minimal YAML serializer (no external dep)."""
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}:")
                lines.append(_to_yaml(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}-")
                lines.append(_to_yaml(item, indent + 1))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    return "\n".join(lines)


def _yaml_scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v)
    if any(c in s for c in ":#{}[]&*!|>'\"%@`") or s != s.strip():
        return json.dumps(s)
    return s


_TRAIN_SCRIPT = '''"""AutoModel Studio — Cloud QLoRA training script (4-bit, bitsandbytes + peft + trl).

Run on a GPU machine (Colab / Kaggle / your own A100):
    pip install -q bitsandbytes peft trl transformers accelerate datasets
    python train_qlora.py
"""
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, BitsAndBytesConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
)
from trl import SFTTrainer

MODEL_REPO = "{repo}"
DATA_PATH = Path("cloud_train.jsonl")
OUTPUT_DIR = Path("qlora_adapter")
MAX_SEQ_LEN = 1024


def load_data():
    rows = [json.loads(l) for l in DATA_PATH.read_text().splitlines() if l.strip()]
    return Dataset.from_list(rows)


def main():
    # 4-bit quantization
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, quantization_config=bnb, device_map="auto",
        trust_remote_code=True)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    data = load_data()

    def fmt(ex):
        msgs = [
            {"role": "system", "content": "You are a helpful, precise assistant."},
            {"role": "user", "content": ex["instruction"] + (f"\\n\\nContext: {ex['input']}" if ex.get("input") else "")},
            {"role": "assistant", "content": ex["output"]},
        ]
        return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

    data = data.map(fmt)

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        fp16=False,
        max_seq_length=MAX_SEQ_LEN,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model, args=args, train_dataset=data,
        processing_class=tokenizer, dataset_text_field="text",
    )
    trainer.train()
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"QLoRA adapter saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
'''


def _write_train_script(job_dir: Path, repo: str) -> Path:
    path = job_dir / "train_qlora.py"
    # Use .replace (not .format) — the template contains literal { } braces
    # (dicts, f-strings) that .format would misinterpret as fields.
    path.write_text(_TRAIN_SCRIPT.replace("{repo}", repo), encoding="utf-8")
    return path


def _write_notebook(job_dir: Path, repo: str, size_b: float) -> Path:
    """Ready-to-run Google Colab / Kaggle notebook."""
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# AutoModel Studio — Cloud QLoRA Training\n",
            f"Fine-tunes **{repo}** ({size_b}B) with 4-bit QLoRA.\n",
            "Works on Google Colab (A100/T4) and Kaggle (P100/T4)."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "source": [
            "# 1. GPU check\n",
            "!nvidia-smi\n",
            "import torch\n",
            "print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "source": [
            "# 2. Install dependencies\n",
            "!pip install -q bitsandbytes peft trl transformers accelerate datasets"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "source": [
            "# 3. (Optional) Authenticate to Hugging Face for gated models\n",
            "# from huggingface_hub import notebook_login\n",
            "# notebook_login()"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "source": [
            "# 4. Run the QLoRA training script (generated by AutoModel Studio)\n",
            "%run train_qlora.py"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "source": [
            "# 5. Quick inference test with the adapter\n",
            "import torch\n",
            "from peft import PeftModel\n",
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n",
            "\n",
            "tok = AutoTokenizer.from_pretrained('qlora_adapter')\n",
            "base = AutoModelForCausalLM.from_pretrained(\n",
            f"    '{repo}', torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)\n",
            "model = PeftModel.from_pretrained(base, 'qlora_adapter')\n",
            "\n",
            "prompt = 'What are the symptoms of type 2 diabetes?'\n",
            "msgs = [{'role': 'user', 'content': prompt}]\n",
            "text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)\n",
            "out = model.generate(tok(text, return_tensors='pt', truncation=True, max_length=512)['input_ids'],\n",
            "                     max_new_tokens=256, do_sample=False)\n",
            "print(tok.decode(out[0], skip_special_tokens=True))"]},
        {"cell_type": "markdown", "metadata": {}, "source": [
            "## Download the adapter\n",
            "The trained LoRA adapter is in `qlora_adapter/`. Download it and serve it with the\n",
            "`serve.py` included in this bundle."]},
    ]
    nb = {
        "nbformat": 4, "nbformat_minor": 5, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }
    path = job_dir / "colab_train.ipynb"
    path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return path


def _write_launch_doc(job_dir: Path, repo: str, size_b: float) -> Path:
    vram = 16 if size_b <= 8 else (24 if size_b <= 13 else 40)
    doc = f"""# GPU Launch Instructions — {repo} ({size_b}B) QLoRA

AutoModel Studio detected that this model does not fit on your local hardware.
This bundle is ready to run on any cloud GPU.

## Requirements
- **Minimum VRAM:** {vram} GB (4-bit QLoRA)
- **Recommended:** 1x A10G (24GB) or T4 (16GB) for 7-8B; A100 (40GB) for 13B+
- **OS:** Linux (Colab/Kaggle images work out of the box)

## Option A — Google Colab (easiest)
1. Go to https://colab.research.google.com
2. *File > Upload notebook* and upload `colab_train.ipynb`
3. *Runtime > Change runtime type > T4 GPU* (or A100 if available)
4. Upload `train_qlora.py` and `cloud_train.jsonl` (or run the notebook cells
   that reference them — they are in this same folder)
5. *Runtime > Run all*
6. Download the `qlora_adapter/` folder when done

## Option B — Kaggle
1. Create a new notebook, set accelerator to *T4 GPU*
2. Upload `train_qlora.py` + `cloud_train.jsonl` to the notebook's *Add Input*
3. Paste the contents of `colab_train.ipynb` cells into the Kaggle notebook
4. Run

## Option C — Your own GPU server
```bash
# 1. Create a conda/venv environment
python -m venv qlora-env && source qlora-env/bin/activate

# 2. Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install bitsandbytes peft trl transformers accelerate datasets

# 3. (Gated models only) authenticate
huggingface-cli login

# 4. Run training
python train_qlora.py

# 5. Serve the adapter
python serve.py   # from the export bundle
```

## What you get
- `qlora_adapter/` — the trained LoRA adapter (adapter_model.safetensors)
- Serve it with the `serve.py` in this bundle (FastAPI `/health` + `/generate`)
- The adapter is typically < 100 MB and can be merged into the base model
  or served standalone with PEFT.

## Troubleshooting
- **OOM:** reduce `per_device_train_batch_size` to 2 and increase
  `gradient_accumulation_steps` to 8 in `train_qlora.py`
- **Gated model 401:** run `huggingface-cli login` and accept the model's
  license terms on the Hugging Face page
- **Slow on T4:** expected — 8B QLoRA on T4 takes ~2-4h for 3 epochs on 200 rows
"""
    path = job_dir / "GPU_LAUNCH.md"
    path.write_text(doc, encoding="utf-8")
    return path


def run(job_dir: Path, profile, intent, hardware, log=print) -> CloudHandoffResult:
    """Execute the cloud handoff track (no local training)."""
    job_dir = Path(job_dir)
    t0 = time.time()
    result = CloudHandoffResult()

    repo, size_b = _resolve_repo(intent)
    result.model_repo = repo
    result.model_size_b = size_b
    log(f"[cloud] target model: {repo} ({size_b}B)")
    log(f"[cloud] hardware gate: is_feasible_local=False "
        f"({hardware.available_ram_gb:.1f} GB RAM, "
        f"{'no CUDA' if not hardware.cuda_available else hardware.gpu_name})")

    # Curate dataset locally
    dataset_path, rows = _curate_dataset(job_dir, profile, intent, log)
    result.dataset_path = str(dataset_path)
    result.dataset_rows = rows

    # Compile artifacts
    result.recipe_path = str(_write_recipe(job_dir, repo, size_b, intent, dataset_path, rows))
    result.train_script_path = str(_write_train_script(job_dir, repo))
    result.notebook_path = str(_write_notebook(job_dir, repo, size_b))
    result.launch_doc_path = str(_write_launch_doc(job_dir, repo, size_b))

    result.metrics = {
        "model_repo": repo,
        "model_size_b": size_b,
        "dataset_rows": rows,
        "artifacts": ["recipe.yaml", "train_qlora.py", "colab_train.ipynb", "GPU_LAUNCH.md"],
        "local_training_seconds": 0.0,
        "handoff_seconds": round(time.time() - t0, 2),
    }
    log(f"[cloud] handoff bundle compiled in {time.time() - t0:.2f}s — "
        f"recipe.yaml, train_qlora.py, colab_train.ipynb, GPU_LAUNCH.md")
    return result
