"""Self-contained FastAPI server — From-Scratch MiniGPT export.

Zero dependency on the parent repo. Endpoints:
  GET  /health    -> {"status": "ok"}
  POST /generate  -> {"prompt": "..."} -> {"response": "..."}
"""
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI
from pydantic import BaseModel
from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))
CFG = META.get("config") or torch.load(BASE / "model.pt", map_location="cpu", weights_only=False)["config"]

app = FastAPI(title=META.get("job_name", "AutoModel Scratch SLM"), version="1.0.0")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg["n_heads"]
        self.d_model = cfg["d_model"]
        self.head_dim = cfg["d_model"] // cfg["n_heads"]
        self.qkv = nn.Linear(cfg["d_model"], 3 * cfg["d_model"])
        self.proj = nn.Linear(cfg["d_model"], cfg["d_model"])

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf"))
        att = torch.nn.functional.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg["d_model"])
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg["d_model"])
        self.mlp = nn.Sequential(
            nn.Linear(cfg["d_model"], cfg["d_ff"]), nn.GELU(),
            nn.Linear(cfg["d_ff"], cfg["d_model"]))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok = nn.Embedding(cfg["vocab"], cfg["d_model"])
        self.pos = nn.Embedding(cfg["seq_len"], cfg["d_model"])
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.ln_f = nn.LayerNorm(cfg["d_model"])
        self.head = nn.Linear(cfg["d_model"], cfg["vocab"], bias=False)
        self.tok.weight = self.head.weight

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


_state = None


def _load():
    global _state
    if _state is None:
        t0 = time.time()
        tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
        ckpt = torch.load(BASE / "model.pt", map_location="cpu", weights_only=False)
        model = MiniGPT(ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _state = (model, tokenizer)
        print(f"[serve] scratch model loaded in {time.time() - t0:.1f}s", flush=True)
    return _state


@app.get("/health")
def health():
    return {"status": "ok", "model": "minigpt-scratch", "params_m": META.get("params_m")}


@app.get("/model_info")
def model_info():
    report = {}
    if (BASE / "eval_report.json").exists():
        report = json.loads((BASE / "eval_report.json").read_text())
    return {"config": CFG, "metrics": report.get("metrics", {})}


@app.post("/generate")
def generate(req: GenerateRequest):
    model, tokenizer = _load()
    prompt_ids = tokenizer.encode(req.prompt).ids
    if not prompt_ids:
        prompt_ids = [tokenizer("[UNK]").ids[0]]
    ids = torch.tensor([prompt_ids[: CFG["seq_len"] // 2]])
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(req.max_new_tokens):
            logits = model(ids)
            next_id = torch.argmax(logits[0, -1]).item()
            ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
            if ids.shape[1] >= CFG["seq_len"]:
                break
        elapsed = time.perf_counter() - t0
    full = tokenizer.decode(ids[0].tolist())
    return {
        "response": full,
        "prompt": req.prompt,
        "latency_ms": round(elapsed * 1000, 1),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
