"""Self-contained FastAPI server — Qwen 2.5 LoRA SLM export.

Zero dependency on the parent repo. Endpoints:
  GET  /health    -> {"status": "ok"}
  POST /generate  -> {"prompt": "..."} -> {"response": "..."}
  GET  /model_info
"""
import json
import os
import time
from pathlib import Path

import torch
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))
BASE_MODEL = META["base_model"]
ADAPTER_DIR = BASE / "adapter"
TOKENIZER_DIR = BASE / "tokenizer"

app = FastAPI(title=META.get("job_name", "AutoModel SLM"), version="1.0.0")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 256
    temperature: float = 0.0


_state = None


def _load():
    global _state
    if _state is None:
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
        model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
        model.eval()
        _state = (model, tokenizer)
        print(f"[serve] model loaded in {time.time() - t0:.1f}s", flush=True)
    return _state


@app.get("/health")
def health():
    return {"status": "ok", "model": "qwen-lora", "base_model": BASE_MODEL}


@app.get("/model_info")
def model_info():
    report = {}
    if (BASE / "eval_report.json").exists():
        report = json.loads((BASE / "eval_report.json").read_text())
    return {
        "base_model": BASE_MODEL,
        "lora": META.get("lora"),
        "metrics": report.get("metrics", {}),
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    model, tokenizer = _load()
    messages = [
        {"role": "system", "content": "You are a helpful, precise assistant."},
        {"role": "user", "content": req.prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    do_sample = req.temperature > 0
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=do_sample,
            temperature=req.temperature if do_sample else 1.0,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        elapsed = time.perf_counter() - t0
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    return {
        "response": response,
        "tokens_generated": n_new,
        "latency_ms": round(elapsed * 1000, 1),
        "ms_per_token": round(elapsed * 1000 / max(n_new, 1), 2),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
