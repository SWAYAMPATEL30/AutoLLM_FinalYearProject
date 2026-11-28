"""Automated Evaluator.

For SLMs: compares Baseline vs. Fine-Tuned (single base model in memory,
using model.disable_adapter()) on held-out test.jsonl for:
  - ROUGE-L
  - Perplexity
  - Response Coherence
  - Domain Fidelity Rate (DFR)
  - Token Latency (ms/token)
  - Failure Mode Resolution

For Tabular ML: Accuracy, Precision, Recall, F1, ROC-AUC (or RMSE/MAE/R²)
on the held-out test split.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def rouge_l(reference: str, hypothesis: str) -> float:
    """ROUGE-L F1 (longest common subsequence based)."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    if not reference.strip():
        return 0.0
    try:
        scores = scorer.score(reference, hypothesis)
        return float(scores["rougeL"].fmeasure)
    except Exception:  # noqa: BLE001
        return 0.0


def perplexity(model, tokenizer, texts: list[str], max_len: int = 512) -> float:
    """Perplexity of `texts` under the model (lower = better fit)."""
    import torch
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            out = model(input_ids=ids, labels=ids)
            nll = out.loss.item()
            total_nll += nll * (ids.shape[1] - 1)
            total_tokens += ids.shape[1] - 1
    if total_tokens == 0:
        return 0.0
    return float(math.exp(min(total_nll / total_tokens, 20.0)))


def response_coherence(text: str) -> float:
    """Heuristic coherence: penalize empty/very short, repeated tokens, no punctuation."""
    text = text.strip()
    if not text:
        return 0.0
    words = text.split()
    if len(words) < 3:
        return 0.2
    score = 1.0
    # Repetition penalty
    if len(words) > 6:
        unique_ratio = len(set(w.lower() for w in words)) / len(words)
        score *= min(1.0, unique_ratio * 1.5)
    # Punctuation/structure bonus
    if re.search(r"[.!?]$", text):
        score *= 1.0
    else:
        score *= 0.9
    # Length sanity
    if len(words) > 300:
        score *= 0.8
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def domain_fidelity_rate(response: str, domain_keywords: list[str]) -> float:
    """DFR: fraction of domain keywords present in the response (0-1)."""
    if not domain_keywords:
        return 1.0
    low = response.lower()
    hits = sum(1 for k in domain_keywords if k.lower() in low)
    return round(hits / len(domain_keywords), 4)


_DOMAIN_KEYWORDS = {
    "medical": ["symptom", "treatment", "patient", "diabetes", "blood", "heart", "health",
                "doctor", "medication", "disease", "clinical", "sleep", "cholesterol", "asthma"],
    "finance": ["interest", "credit", "loan", "investment", "fund", "debt", "score",
                "diversification", "401(k)", "savings", "portfolio", "fraud"],
    "legal": ["contract", "law", "clause", "liability", "compliance", "court", "agreement"],
    "retail": ["customer", "product", "order", "inventory", "churn", "sales", "return"],
    "education": ["student", "exam", "learning", "course", "tutor", "grade"],
    "code": ["function", "code", "python", "api", "variable", "error", "class"],
    "general": ["answer", "information", "explain"],
}


def token_latency_ms(model, tokenizer, prompt: str, max_new_tokens: int = 64) -> float:
    """Measure generation latency in ms/token."""
    import torch
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
        elapsed = time.perf_counter() - t0
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    if n_new <= 0:
        return 0.0
    return round(elapsed * 1000.0 / n_new, 2)


def failure_mode_resolution(baseline_resp: str, ft_resp: str, reference: str) -> float:
    """Did fine-tuning fix a failure? 1.0 if baseline was bad and FT is better."""
    base_rouge = rouge_l(reference, baseline_resp)
    ft_rouge = rouge_l(reference, ft_resp)
    if base_rouge < 0.2 and ft_rouge >= base_rouge:
        return 1.0
    if ft_rouge > base_rouge + 0.05:
        return 0.75
    if abs(ft_rouge - base_rouge) <= 0.05:
        return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# SLM evaluation (baseline vs fine-tuned, single model in memory)
# ---------------------------------------------------------------------------


@dataclass
class SLMComparison:
    baseline: dict = field(default_factory=dict)
    fine_tuned: dict = field(default_factory=dict)
    improvement: dict = field(default_factory=dict)
    samples: list[dict] = field(default_factory=list)


def evaluate_slm(job_dir: Path, base_model: str, adapter_path: str,
                 test_path: str, domain: str = "general",
                 max_samples: int = 8, log=print) -> SLMComparison:
    """Baseline vs Fine-Tuned comparison using model.disable_adapter()."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    job_dir = Path(job_dir)
    t0 = time.time()
    comp = SLMComparison()
    keywords = _DOMAIN_KEYWORDS.get(domain, _DOMAIN_KEYWORDS["general"])

    # Load test set
    test_records = []
    if test_path and Path(test_path).exists():
        with open(test_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    test_records.append(json.loads(line))
    if not test_records:
        raise RuntimeError(f"no test data at {test_path}")
    test_records = test_records[:max_samples]
    log(f"[eval] SLM comparison on {len(test_records)} held-out samples "
        f"(base={base_model}, adapter={Path(adapter_path).name})")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, device_map="cpu", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    def generate_with(m, use_adapter: bool, prompt: str, max_new: int = 128) -> str:
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": "You are a helpful, precise assistant."},
             {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        if use_adapter:
            with torch.no_grad():
                out = m.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
        else:
            with m.disable_adapter(), torch.no_grad():
                out = m.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()

    base_rouges, ft_rouges = [], []
    base_coher, ft_coher = [], []
    base_dfr, ft_dfr = [], []
    base_lat, ft_lat = [], []
    fmr_scores = []

    for i, rec in enumerate(test_records):
        prompt = str(rec.get("instruction") or rec.get("question") or "").strip()
        reference = str(rec.get("output") or rec.get("answer") or "").strip()
        if not prompt or not reference:
            continue
        log(f"[eval] sample {i + 1}/{len(test_records)}: {prompt[:70]}")

        t0b = time.perf_counter()
        base_resp = generate_with(model, use_adapter=False, prompt=prompt)
        base_lat.append((time.perf_counter() - t0b) * 1000.0)

        t0f = time.perf_counter()
        ft_resp = generate_with(model, use_adapter=True, prompt=prompt)
        ft_lat.append((time.perf_counter() - t0f) * 1000.0)

        b_r, f_r = rouge_l(reference, base_resp), rouge_l(reference, ft_resp)
        base_rouges.append(b_r)
        ft_rouges.append(f_r)
        base_coher.append(response_coherence(base_resp))
        ft_coher.append(response_coherence(ft_resp))
        base_dfr.append(domain_fidelity_rate(base_resp, keywords))
        ft_dfr.append(domain_fidelity_rate(ft_resp, keywords))
        fmr_scores.append(failure_mode_resolution(base_resp, ft_resp, reference))
        comp.samples.append({
            "prompt": prompt, "reference": reference[:300],
            "baseline_response": base_resp[:300], "fine_tuned_response": ft_resp[:300],
            "baseline_rouge_l": round(b_r, 4), "fine_tuned_rouge_l": round(f_r, 4),
        })

    # Perplexity on reference texts (model fit)
    refs = [str(r.get("output", "")) for r in test_records if r.get("output")]
    with model.disable_adapter():
        base_ppl = perplexity(model, tokenizer, refs[:4])
    ft_ppl = perplexity(model, tokenizer, refs[:4])

    def agg(xs):
        return round(float(np.mean(xs)), 4) if xs else 0.0

    comp.baseline = {
        "rouge_l": agg(base_rouges), "perplexity": round(base_ppl, 2),
        "coherence": agg(base_coher), "domain_fidelity_rate": agg(base_dfr),
        "token_latency_ms": agg([l / 64 for l in base_lat]) if base_lat else 0.0,
    }
    comp.fine_tuned = {
        "rouge_l": agg(ft_rouges), "perplexity": round(ft_ppl, 2),
        "coherence": agg(ft_coher), "domain_fidelity_rate": agg(ft_dfr),
        "token_latency_ms": agg([l / 64 for l in ft_lat]) if ft_lat else 0.0,
    }
    comp.improvement = {
        "rouge_l_delta": round(comp.fine_tuned["rouge_l"] - comp.baseline["rouge_l"], 4),
        "perplexity_delta": round(comp.baseline["perplexity"] - comp.fine_tuned["perplexity"], 2),
        "coherence_delta": round(comp.fine_tuned["coherence"] - comp.baseline["coherence"], 4),
        "dfr_delta": round(comp.fine_tuned["domain_fidelity_rate"] - comp.baseline["domain_fidelity_rate"], 4),
        "failure_mode_resolution": agg(fmr_scores),
    }
    log(f"[eval] baseline: ROUGE-L={comp.baseline['rouge_l']} PPL={comp.baseline['perplexity']} "
        f"DFR={comp.baseline['domain_fidelity_rate']}")
    log(f"[eval] fine-tuned: ROUGE-L={comp.fine_tuned['rouge_l']} PPL={comp.fine_tuned['perplexity']} "
        f"DFR={comp.fine_tuned['domain_fidelity_rate']}")
    log(f"[eval] improvement: dROUGE={comp.improvement['rouge_l_delta']} "
        f"FMR={comp.improvement['failure_mode_resolution']} "
        f"({time.time() - t0:.1f}s)")
    return comp


# ---------------------------------------------------------------------------
# Tabular evaluation
# ---------------------------------------------------------------------------


def evaluate_tabular(job_dir: Path, model_path: str, test_path: str,
                     target: str, is_classification: bool, classes: list[str],
                     log=print) -> dict:
    """Evaluate a pickled tabular model on the held-out test split."""
    import pickle
    import pandas as pd
    from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                                 mean_squared_error, precision_score, r2_score,
                                 recall_score, roc_auc_score)

    with open(model_path, "rb") as fh:
        model = pickle.load(fh)
    test = pd.read_csv(test_path)
    y = test[target]
    X = test.drop(columns=[target])
    if is_classification:
        # Keep numeric targets (e.g. 0/1) as ints to match model predictions
        if pd.api.types.is_numeric_dtype(y):
            y = y.astype(int)
        else:
            y = y.astype(str)
    y_pred = model.predict(X)
    if is_classification:
        metrics = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "precision": round(float(precision_score(y, y_pred, average="macro", zero_division=0)), 4),
            "recall": round(float(recall_score(y, y_pred, average="macro", zero_division=0)), 4),
            "f1": round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4),
        }
        try:
            if len(classes) == 2:
                metrics["roc_auc"] = round(float(roc_auc_score(y, y_pred)), 4)
            else:
                proba = model.predict_proba(X)
                metrics["roc_auc"] = round(float(roc_auc_score(y, proba, multi_class="ovr", average="macro")), 4)
        except Exception:  # noqa: BLE001
            pass
    else:
        y = y.astype(float)
        metrics = {
            "rmse": round(float(np.sqrt(mean_squared_error(y, y_pred))), 4),
            "mae": round(float(mean_absolute_error(y, y_pred)), 4),
            "r2": round(float(r2_score(y, y_pred)), 4),
        }
    log(f"[eval] tabular held-out test metrics: {metrics}")
    return metrics
