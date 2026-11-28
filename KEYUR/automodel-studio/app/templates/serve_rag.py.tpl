"""Self-contained FastAPI server — PDF/Document/CSV RAG export.

BM25 retrieval over document or structured CSV row chunks + local Qwen grounded
answers with source citations. Zero dependency on the parent repo. Endpoints:
  GET  /          -> Web Playground (index.html)
  GET  /health    -> {"status": "ok"}
  POST /generate  -> {"prompt": "..."} -> {"response": "...", "citations": [...]}
"""
import json
import math
import os
import re
import time
import unicodedata
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))

with open(BASE / "chunks.jsonl", "r", encoding="utf-8") as _fh:
    CHUNKS = [json.loads(line) for line in _fh if line.strip()]

app = FastAPI(title=META.get("job_name", "AutoModel RAG"), version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse)
def playground_ui():
    html_path = BASE / "index.html"
    return html_path.read_text(encoding="utf-8") if html_path.exists() else "<h1>AutoModel RAG Server</h1>"


class GenerateRequest(BaseModel):
    prompt: str
    top_k: int = 3
    max_new_tokens: int = 256


# ---------------------------------------------------------------------------
# BM25 index (pure Python, Unicode-normalized)
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(ch)
    )


def _tokenize(text: str) -> list[str]:
    norm = _normalize(text)
    base_toks = re.findall(r"[a-z0-9_-]+", norm)
    split_toks = re.findall(r"[a-z0-9]+", norm)
    return base_toks + [t for t in split_toks if t not in base_toks]


_N = len(CHUNKS)
_DOC_TF: list[dict[str, int]] = []
_DOC_LEN: list[int] = []
_DOC_FREQ: dict[str, int] = {}
for _c in CHUNKS:
    _toks = _tokenize(_c["text"])
    _tf: dict[str, int] = {}
    for _t in _toks:
        _tf[_t] = _tf.get(_t, 0) + 1
    for _t in _tf:
        _DOC_FREQ[_t] = _DOC_FREQ.get(_t, 0) + 1
    _DOC_TF.append(_tf)
    _DOC_LEN.append(len(_toks))
_AVG_DL = (sum(_DOC_LEN) / _N) if _N else 1.0
_K1, _B = 1.5, 0.75


def _bm25_search(query: str, top_k: int) -> list[tuple[float, int]]:
    q_toks = _tokenize(query)
    scores = []
    for i, tf in enumerate(_DOC_TF):
        s = 0.0
        dl = _DOC_LEN[i] or 1
        for t in set(q_toks):
            if t in tf:
                df = _DOC_FREQ[t]
                idf = math.log(1.0 + (_N - df + 0.5) / (df + 0.5))
                s += idf * (tf[t] * (_K1 + 1)) / (tf[t] + _K1 * (1 - _B + _B * dl / _AVG_DL))
        scores.append((s, i))
    scores.sort(reverse=True)
    return scores[:top_k]


# ---------------------------------------------------------------------------
# Qwen generation (lazy load, CPU-safe without accelerate device_map)
# ---------------------------------------------------------------------------

_state = None


def _load_llm():
    global _state
    if _state is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.time()
        model_name = META["model"]
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, trust_remote_code=True
        ).to("cpu")
        model.eval()
        _state = (model, tokenizer)
        print(f"[serve] RAG LLM loaded in {time.time() - t0:.1f}s", flush=True)
    return _state


def _grounded_answer_llm(question: str, context: str) -> str:
    model, tokenizer = _load_llm()
    import torch
    system = ("You are a document & tabular QA assistant. Answer ONLY using the provided context. "
              "Extract exact field values when asked. If the answer is not in the context, say so. Cite sources like [1], [2].")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}\n\nAnswer the question concisely using the exact value from the context:"},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=3072)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id,
                             eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _grounded_answer_fallback(question: str, hits: list[tuple[float, int]]) -> str:
    """Deterministic extractive answer (supports both prose and key-value CSV rows)."""
    if not hits:
        return "No relevant passages found in the document."
    best = CHUNKS[hits[0][1]]["text"]
    q_toks = set(_tokenize(question))

    # Structured CSV key-value record support
    if " | " in best:
        fields = [f.strip() for f in best.split(" | ") if ":" in f]
        matched = [f for f in fields if q_toks & set(_tokenize(f.split(":", 1)[0]))]
        if matched:
            return " | ".join(matched[:4])
        return " | ".join(fields[:6])

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best) if len(s.strip()) > 20]
    if not sentences:
        return best[:600]
    ranked = sorted(sentences, key=lambda s: -len(q_toks & set(_tokenize(s))))
    return " ".join(ranked[:2])[:600]


@app.get("/health")
def health():
    return {"status": "ok", "model": "rag", "n_chunks": _N, "llm": META["model"]}


@app.get("/model_info")
def model_info():
    report = {}
    if (BASE / "eval_report.json").exists():
        report = json.loads((BASE / "eval_report.json").read_text())
    return {"n_chunks": _N, "model": META["model"], "metrics": report.get("metrics", {})}


@app.post("/generate")
def generate(req: GenerateRequest):
    hits = _bm25_search(req.prompt, req.top_k)
    if not hits:
        return {"response": "No relevant passages found in the document.", "citations": []}
    context = "\n\n".join(
        f"[{i + 1}] {CHUNKS[idx]['text'][:700]}" for i, (_, idx) in enumerate(hits))
    citations = [
        {"source": f"chunk_{idx + 1}", "excerpt": CHUNKS[idx]["text"][:220], "score": round(s, 4)}
        for s, idx in hits
    ]
    try:
        answer = _grounded_answer_llm(req.prompt, context)
        engine = "qwen"
    except Exception as exc:  # noqa: BLE001
        answer = _grounded_answer_fallback(req.prompt, hits)
        engine = f"extractive-fallback ({type(exc).__name__})"
    return {"response": answer, "citations": citations, "engine": engine}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
