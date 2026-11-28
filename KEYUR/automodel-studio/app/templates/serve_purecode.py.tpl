"""Self-contained FastAPI server — From-Scratch Pure Code Engine export.

Zero-training deterministic grounded engine (TF-IDF retrieval). Endpoints:
  GET  /health    -> {"status": "ok"}
  POST /generate  -> {"prompt": "..."} -> {"response": "...", "sources": [...]}
"""
import json
import math
import os
import re
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))

with open(BASE / "kb.jsonl", "r", encoding="utf-8") as _fh:
    KB = [json.loads(line) for line in _fh if line.strip()]

app = FastAPI(title=META.get("job_name", "AutoModel Pure Code Engine"), version="1.0.0")


class GenerateRequest(BaseModel):
    prompt: str
    top_k: int = 3


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Build TF-IDF index at import time (zero training delay)
_N = len(KB)
_DOC_TF: list[dict[str, float]] = []
_DOC_FREQ: dict[str, int] = {}
for _doc in KB:
    _text = f"{_doc.get('instruction', '')} {_doc.get('input', '')} {_doc.get('output', '')}"
    _tf: dict[str, float] = {}
    for _t in _tokenize(_text):
        _tf[_t] = _tf.get(_t, 0.0) + 1
    for _t in _tf:
        _DOC_FREQ[_t] = _DOC_FREQ.get(_t, 0) + 1
    _DOC_TF.append(_tf)
_IDF = {t: math.log((_N + 1) / (d + 1)) + 1.0 for t, d in _DOC_FREQ.items()}


def _score(query: str, idx: int) -> float:
    q_toks = _tokenize(query)
    tf = _DOC_TF[idx]
    return sum((1.0 + math.log(tf[t])) * _IDF.get(t, 1.0) for t in set(q_toks) if t in tf)


class GenerateResponse(BaseModel):
    response: str
    sources: list
    score: float


@app.get("/health")
def health():
    return {"status": "ok", "model": "pure-code-engine", "kb_size": _N}


@app.get("/model_info")
def model_info():
    return {"engine": "TF-IDF grounded (zero training)", "kb_size": _N}


@app.post("/generate")
def generate(req: GenerateRequest) -> GenerateResponse:
    if not KB:
        return GenerateResponse(response="No knowledge base loaded.", sources=[], score=0.0)
    scores = sorted((( _score(req.prompt, i), i) for i in range(_N)), reverse=True)
    top = scores[: req.top_k]
    best_score, best_idx = top[0]
    best = KB[best_idx]
    sources = [
        {"doc_id": i, "instruction": str(KB[i].get("instruction", ""))[:120], "score": round(s, 4)}
        for s, i in top
    ]
    return GenerateResponse(
        response=str(best.get("output", "")).strip(),
        sources=sources,
        score=round(best_score, 4),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
