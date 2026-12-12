"""In-process playground proxy — serves the exported model for the Web UI.

Endpoints (wired in main.py):
  POST /api/jobs/{id}/proxy/generate  — chat/generate (SLM, RAG, scratch, pure-code)
  POST /api/jobs/{id}/proxy/predict   — tabular prediction
  POST /api/jobs/{id}/proxy/compare   — base vs fine-tuned side-by-side (qwen_lora)

Models are loaded once per job and cached in-process.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd

_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def _export_dir(job_id: str) -> Path:
    from .core.config import JOBS_DIR
    return JOBS_DIR / job_id / "export"


def _meta(job_id: str) -> dict:
    p = _export_dir(job_id) / "model_meta.json"
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Tabular
# ---------------------------------------------------------------------------


def _tabular_model(job_id: str):
    key = f"tab:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            import pickle
            with open(_export_dir(job_id) / "model.pkl", "rb") as fh:
                _CACHE[key] = pickle.load(fh)
    return _CACHE[key]


def _autonomous_infer(job_id: str):
    key = f"auto:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            import importlib.util
            infer_path = _export_dir(job_id) / "infer_custom.py"
            spec = importlib.util.spec_from_file_location(f"infer_custom_{job_id}", str(infer_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "_get_model"):
                mod._get_model()
            _CACHE[key] = mod
    return _CACHE[key]


def _coerce_autonomous_payload(meta: dict, payload: dict) -> dict:
    data = dict(payload or {})
    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        try:
            parsed = json.loads(prompt)
            if isinstance(parsed, dict):
                data.update(parsed)
        except Exception:  # noqa: BLE001
            for k, v in re.findall(r"([A-Za-z0-9_%()]+)\s*[:=]\s*([^,;\n]+)", prompt):
                v = v.strip()
                try:
                    data[k] = float(v) if "." in v else int(v)
                except ValueError:
                    data[k] = v
    features = meta.get("features") or []
    ftypes = meta.get("feature_types") or {}
    if features:
        for col in features:
            if col not in data or data[col] is None:
                data[col] = 0.0 if ftypes.get(col) == "numeric" else "unknown"
    return data


def predict_autonomous(job_id: str, payload: dict) -> dict:
    meta = _meta(job_id)
    mod = _autonomous_infer(job_id)
    merged = _coerce_autonomous_payload(meta, payload)
    out = mod.predict(merged)
    if not isinstance(out, dict):
        return {"prediction": out}
    return out


def predict_tabular(job_id: str, features: dict) -> dict:
    meta = _meta(job_id)
    if meta.get("track") == "autonomous_codegen":
        return predict_autonomous(job_id, features)
    model = _tabular_model(job_id)
    row = {}
    for col in meta["features"]:
        if col in features and features[col] is not None:
            row[col] = features[col]
        elif meta["feature_types"].get(col) == "numeric":
            row[col] = 0.0
        else:
            row[col] = "unknown"
    df = pd.DataFrame([row])[meta["features"]]
    pred = model.predict(df)
    out: dict[str, Any] = {"prediction": pred[0].item() if hasattr(pred[0], "item") else pred[0]}
    if meta["is_classification"]:
        proba = model.predict_proba(df)[0]
        out["class"] = str(pred[0])
        out["probabilities"] = {c: round(float(p), 4) for c, p in zip(meta["classes"], proba)}
    return out


# ---------------------------------------------------------------------------
# Qwen LoRA (chat + compare)
# ---------------------------------------------------------------------------


def _qwen_state(job_id: str):
    key = f"qwen:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            meta = _meta(job_id)
            base_model = meta["base_model"]
            t0 = time.time()
            tokenizer = AutoTokenizer.from_pretrained(str(_export_dir(job_id) / "tokenizer"),
                                                      trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            base = AutoModelForCausalLM.from_pretrained(
                base_model, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
            model = PeftModel.from_pretrained(base, str(_export_dir(job_id) / "adapter"))
            model.eval()
            _CACHE[key] = (model, tokenizer)
            print(f"[playground] qwen loaded for {job_id} in {time.time() - t0:.1f}s", flush=True)
    return _CACHE[key]


def _qwen_generate(model, tokenizer, prompt: str, use_adapter: bool,
                   max_new: int = 256) -> tuple[str, float]:
    import torch
    messages = [
        {"role": "system", "content": "You are a helpful, precise assistant."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        t0 = time.perf_counter()
        if use_adapter:
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
        else:
            with model.disable_adapter():
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id,
                                     eos_token_id=tokenizer.eos_token_id)
        elapsed = time.perf_counter() - t0
    resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return resp, elapsed * 1000


def generate_qwen(job_id: str, prompt: str) -> dict:
    model, tokenizer = _qwen_state(job_id)
    resp, ms = _qwen_generate(model, tokenizer, prompt, use_adapter=True)
    return {"response": resp, "latency_ms": round(ms, 1)}


def compare_qwen(job_id: str, prompt: str) -> dict:
    model, tokenizer = _qwen_state(job_id)
    base_resp, base_ms = _qwen_generate(model, tokenizer, prompt, use_adapter=False)
    ft_resp, ft_ms = _qwen_generate(model, tokenizer, prompt, use_adapter=True)
    return {"baseline": base_resp, "baseline_ms": round(base_ms, 1),
            "fine_tuned": ft_resp, "fine_tuned_ms": round(ft_ms, 1)}


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------


def _rag_state(job_id: str):
    key = f"rag:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            export = _export_dir(job_id)
            with open(export / "chunks.jsonl", "r", encoding="utf-8") as fh:
                chunks = [json.loads(l) for l in fh if l.strip()]
            _CACHE[key] = chunks
    return _CACHE[key]


def _bm25(chunks: list[dict], query: str, top_k: int = 3) -> list[tuple[float, int]]:
    def toks(t):
        return re.findall(r"[a-z0-9]+", t.lower())
    n = len(chunks)
    doc_tf, doc_len, df = [], [], {}
    for c in chunks:
        ts = toks(c["text"])
        tf = {}
        for t in ts:
            tf[t] = tf.get(t, 0) + 1
        for t in tf:
            df[t] = df.get(t, 0) + 1
        doc_tf.append(tf)
        doc_len.append(len(ts))
    avg = sum(doc_len) / max(n, 1)
    q = set(toks(query))
    scores = []
    for i, tf in enumerate(doc_tf):
        s = 0.0
        dl = doc_len[i] or 1
        for t in q:
            if t in tf:
                idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * (tf[t] * 2.5) / (tf[t] + 1.5 * (1 - 0.75 + 0.75 * dl / avg))
        scores.append((s, i))
    scores.sort(reverse=True)
    return scores[:top_k]


def generate_rag(job_id: str, prompt: str) -> dict:
    chunks = _rag_state(job_id)
    hits = _bm25(chunks, prompt, 3)
    if not hits or hits[0][0] <= 0:
        return {"response": "No relevant passages found in the document.", "citations": []}
    citations = [
        {"source": f"chunk_{idx + 1}", "excerpt": chunks[idx]["text"][:200], "score": round(s, 4)}
        for s, idx in hits
    ]
    # Try Qwen grounded generation; fall back to extractive
    meta = _meta(job_id)
    try:
        model, tokenizer = _qwen_state_for_rag(job_id, meta["model"])
        context = "\n\n".join(f"[{i + 1}] {chunks[idx]['text'][:500]}" for i, (_, idx) in enumerate(hits))
        messages = [
            {"role": "system", "content": "You are a document QA assistant. Answer ONLY using the provided context. Cite sources like [1], [2]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {prompt}"},
        ]
        import torch
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
        resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return {"response": resp, "citations": citations, "engine": "qwen"}
    except Exception as exc:  # noqa: BLE001
        best = chunks[hits[0][1]]["text"]
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best) if len(s.strip()) > 20]
        q_toks = set(re.findall(r"[a-z0-9]+", prompt.lower()))
        ranked = sorted(sentences, key=lambda s: -len(q_toks & set(re.findall(r"[a-z0-9]+", s.lower()))))
        return {"response": " ".join(ranked[:2])[:600], "citations": citations,
                "engine": f"extractive-fallback ({type(exc).__name__})"}


def _qwen_state_for_rag(job_id: str, model_name: str):
    key = f"ragllm:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
            model.eval()
            _CACHE[key] = (model, tokenizer)
    return _CACHE[key]


# ---------------------------------------------------------------------------
# Scratch MiniGPT
# ---------------------------------------------------------------------------


def _scratch_state(job_id: str):
    key = f"scratch:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            import torch
            from tokenizers import Tokenizer
            export = _export_dir(job_id)
            meta = _meta(job_id)
            tokenizer = Tokenizer.from_file(str(export / "tokenizer.json"))
            ckpt = torch.load(export / "model.pt", map_location="cpu", weights_only=False)
            # Build the MiniGPT architecture (same as training)
            from .tracks.from_scratch import MiniGPTFactory
            model = MiniGPTFactory(ckpt["config"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            _CACHE[key] = (model, tokenizer, ckpt["config"])
    return _CACHE[key]


def generate_scratch(job_id: str, prompt: str, max_new: int = 64) -> dict:
    import torch
    model, tokenizer, ckpt_cfg = _scratch_state(job_id)
    meta = _meta(job_id)
    cfg = meta.get("config") or ckpt_cfg
    ids = torch.tensor([tokenizer.encode(prompt).ids[: cfg["seq_len"] // 2] or [0]])
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(max_new):
            logits = model(ids)
            nxt = torch.argmax(logits[0, -1]).item()
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
            if ids.shape[1] >= cfg["seq_len"]:
                break
        ms = (time.perf_counter() - t0) * 1000
    return {"response": tokenizer.decode(ids[0].tolist()), "latency_ms": round(ms, 1)}


# ---------------------------------------------------------------------------
# Pure code engine
# ---------------------------------------------------------------------------


def generate_purecode(job_id: str, prompt: str) -> dict:
    key = f"pure:{job_id}"
    with _LOCK:
        if key not in _CACHE:
            with open(_export_dir(job_id) / "kb.jsonl", "r", encoding="utf-8") as fh:
                _CACHE[key] = [json.loads(l) for l in fh if l.strip()]
    kb = _CACHE[key]

    def toks(t):
        return re.findall(r"[a-z0-9]+", t.lower())
    n = len(kb)
    doc_tf, df = [], {}
    for d in kb:
        ts = toks(f"{d.get('instruction', '')} {d.get('input', '')} {d.get('output', '')}")
        tf = {}
        for t in ts:
            tf[t] = tf.get(t, 0) + 1
        for t in tf:
            df[t] = df.get(t, 0) + 1
        doc_tf.append(tf)
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    q = set(toks(prompt))
    scores = []
    for i, tf in enumerate(doc_tf):
        scores.append((sum((1 + math.log(tf[t])) * idf.get(t, 1.0) for t in q if t in tf), i))
    scores.sort(reverse=True)
    top = scores[:3]
    best_s, best_i = top[0]
    return {
        "response": str(kb[best_i].get("output", "")).strip(),
        "sources": [{"doc_id": i, "instruction": str(kb[i].get("instruction", ""))[:120],
                     "score": round(s, 4)} for s, i in top],
        "score": round(best_s, 4),
    }


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def dispatch_generate(job_id: str, prompt: str) -> dict:
    meta = _meta(job_id)
    track = meta.get("track")
    sub = meta.get("sub_mode")
    if track == "qwen_lora":
        return generate_qwen(job_id, prompt)
    if track == "rag_pipeline":
        return generate_rag(job_id, prompt)
    if track == "from_scratch":
        if sub == "pure_code":
            return generate_purecode(job_id, prompt)
        return generate_scratch(job_id, prompt)
    if track == "autonomous_codegen":
        out = predict_autonomous(job_id, {"prompt": prompt})
        if isinstance(out, dict) and "response" not in out:
            out["response"] = json.dumps(out, indent=2, default=str)
        return out
    return {"response": "this track has no /generate endpoint", "error": "unsupported"}


def dispatch_compare(job_id: str, prompt: str) -> dict:
    meta = _meta(job_id)
    if meta.get("track") == "qwen_lora":
        return compare_qwen(job_id, prompt)
    return {"error": "compare only supported for qwen_lora"}
