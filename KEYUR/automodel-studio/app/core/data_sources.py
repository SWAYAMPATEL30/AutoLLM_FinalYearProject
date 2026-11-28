"""Dataset Acquisition — 3 sources:
  1. Uploaded user data (handled by the orchestrator)
  2. Live Hugging Face Hub search, reranked with BAAI/bge-reranker-base +
     logarithmic community popularity prior:
         score = rerank_score + 2.0*log10(downloads) + 1.2*log10(likes+1)
     with language filtering
  3. Autonomous synthetic generator & augmenter (fallback when no dataset
     is provided/found, or when data is too small/imbalanced)
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import RERANKER, hf_search_enabled, test_mode


@dataclass
class AcquiredDataset:
    path: str
    source: str  # "huggingface" | "synthetic"
    dataset_id: Optional[str] = None
    rows: int = 0
    notes: list[str] = None

    def __post_init__(self):
        if self.notes is None:
            self.notes = []


# ---------------------------------------------------------------------------
# Hugging Face Hub search
# ---------------------------------------------------------------------------


def _popularity_prior(downloads: int, likes: int) -> float:
    """Logarithmic community popularity prior."""
    return 2.0 * math.log10(max(downloads, 1)) + 1.2 * math.log10(max(likes, 1) + 1)


def _language_ok(tags: list[str], language: str) -> bool:
    if language in ("en", "english"):
        return True  # English is the default; accept anything
    return any(t == language or t.startswith(language) for t in tags)


def search_huggingface(queries: list[str], language: str = "en",
                       top_k: int = 5, log=print) -> list[dict]:
    """Search HF Hub datasets for each query; return candidate metadata."""
    if not hf_search_enabled():
        log("[data] HF search disabled (AUTOMODEL_HF_SEARCH=0)")
        return []
    try:
        from huggingface_hub import HfApi
        api = HfApi()
    except Exception as exc:  # noqa: BLE001
        log(f"[data] HF Hub unavailable: {exc}")
        return []

    candidates: dict[str, dict] = {}
    for query in queries:
        try:
            results = list(api.list_datasets(search=query, sort="downloads",
                                             limit=top_k, full=True))
        except Exception as exc:  # noqa: BLE001
            log(f"[data] HF search failed for '{query}': {exc}")
            continue
        for ds in results:
            tags = list(getattr(ds, "tags", []) or [])
            if not _language_ok(tags, language):
                continue
            candidates[ds.id] = {
                "id": ds.id,
                "downloads": int(getattr(ds, "downloads", 0) or 0),
                "likes": int(getattr(ds, "likes", 0) or 0),
                "tags": tags,
                "prior": _popularity_prior(int(getattr(ds, "downloads", 0) or 0),
                                           int(getattr(ds, "likes", 0) or 0)),
            }
    log(f"[data] HF search: {len(candidates)} unique candidates across {len(queries)} queries")
    return list(candidates.values())


def _rerank(candidates: list[dict], query: str, log=print) -> list[dict]:
    """Rerank candidates with bge-reranker-base; fall back to popularity prior."""
    if not candidates:
        return candidates
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        log("[data] loading BAAI/bge-reranker-base for reranking...")
        tok = AutoTokenizer.from_pretrained(RERANKER)
        model = AutoModelForSequenceClassification.from_pretrained(RERANKER)
        model.eval()
        pairs = [(query, c["id"]) for c in candidates]
        inputs = tok(pairs, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            scores = model(**inputs).logits.squeeze(-1).tolist()
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        del model, tok, inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        log(f"[data] reranker unavailable ({exc}); using popularity prior only")
        for c in candidates:
            c["rerank_score"] = 0.0

    for c in candidates:
        c["final_score"] = c.get("rerank_score", 0.0) + c["prior"]
    candidates.sort(key=lambda c: c["final_score"], reverse=True)
    for c in candidates[:5]:
        log(f"[data]   candidate {c['id']}: rerank={c.get('rerank_score', 0):.2f} "
            f"prior={c['prior']:.2f} final={c['final_score']:.2f}")
    return candidates


def _load_hf_dataset(dataset_id: str, subset: str, job_dir: Path,
                     max_rows: int, log=print) -> Optional[Path]:
    """Download a HF dataset subset to a local .jsonl file."""
    try:
        from datasets import load_dataset
    except Exception as exc:  # noqa: BLE001
        log(f"[data] `datasets` library unavailable: {exc}")
        return None
    try:
        if subset:
            ds = load_dataset(dataset_id, subset, split="train", streaming=True)
        else:
            ds = load_dataset(dataset_id, split="train", streaming=True)
        rows = []
        for i, row in enumerate(ds):
            if i >= max_rows:
                break
            rows.append({k: (v if isinstance(v, (str, int, float, bool, list, dict)) else str(v))
                         for k, v in row.items()})
        if not rows:
            return None
        data_dir = job_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        out = data_dir / f"hf_{re.sub(r'[^a-zA-Z0-9]+', '_', dataset_id)}_{subset or 'default'}.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        log(f"[data] downloaded {len(rows)} rows from {dataset_id} ({subset or 'default'})")
        return out
    except Exception as exc:  # noqa: BLE001
        log(f"[data] failed to load {dataset_id}/{subset}: {exc}")
        return None


def acquire_from_hf(queries: list[str], language: str, job_dir: Path,
                    schema_hint: str, log=print) -> Optional[AcquiredDataset]:
    """Search + rerank + download the best matching HF dataset."""
    candidates = search_huggingface(queries, language, log=log)
    if not candidates:
        return None
    best_query = queries[0] if queries else "dataset"
    ranked = _rerank(candidates, best_query, log)
    max_rows = 400 if test_mode() else 2000

    for cand in ranked[:5]:
        # Try the default config first, then a couple of common subsets
        subsets = ["default", ""]
        if schema_hint == "INSTRUCTION_QA":
            subsets = ["default", "alpaca", "databricks_dolly_15k", "glaive_function_calling"]
        for subset in subsets:
            path = _load_hf_dataset(cand["id"], subset, job_dir, max_rows, log)
            if path is not None:
                return AcquiredDataset(
                    path=str(path), source="huggingface",
                    dataset_id=cand["id"], rows=max_rows,
                    notes=[f"selected {cand['id']} (final_score={cand['final_score']:.2f})"])
    return None


# ---------------------------------------------------------------------------
# Autonomous synthetic generator
# ---------------------------------------------------------------------------

_MEDICAL_QA = [
    ("What are the common symptoms of type 2 diabetes?", "Common symptoms include increased thirst, frequent urination, fatigue, blurred vision, and slow-healing sores. Early diagnosis through blood sugar testing is important."),
    ("How often should an adult get a blood pressure check?", "Most adults should have their blood pressure checked at least once every two years, or more often if it is elevated or they have risk factors such as obesity or a family history of hypertension."),
    ("What is the recommended daily water intake for adults?", "A common guideline is about 2.7 liters for women and 3.7 liters for men per day, including all beverages and water-rich foods. Individual needs vary with activity and climate."),
    ("What are the warning signs of a heart attack?", "Warning signs include chest pain or pressure, shortness of breath, nausea, cold sweat, and pain in the arm, jaw, or back. Seek emergency care immediately if these occur."),
    ("How does high cholesterol affect heart health?", "High LDL cholesterol can build up in artery walls as plaque, narrowing arteries and increasing the risk of heart attack and stroke. Diet, exercise, and sometimes medication can lower it."),
    ("What is the difference between a virus and a bacteria?", "Viruses are smaller, need a host cell to replicate, and are treated with antivirals or the immune system. Bacteria are single-celled organisms that can often be treated with antibiotics."),
    ("How much sleep do adults need per night?", "Most adults need 7 to 9 hours of quality sleep per night. Consistent sleep schedules improve cardiovascular health, memory, and immune function."),
    ("What are the benefits of regular exercise?", "Regular exercise strengthens the heart, improves circulation, helps control weight, reduces stress, and lowers the risk of type 2 diabetes and many cancers."),
    ("What should I eat to lower my blood sugar?", "Focus on high-fiber foods like vegetables, legumes, and whole grains, lean proteins, and healthy fats. Limit sugary drinks and refined carbohydrates, and pair carbs with protein or fiber."),
    ("How is asthma diagnosed and managed?", "Asthma is diagnosed with spirometry and peak flow tests. Management includes avoiding triggers, using rescue inhalers for symptoms, and controller medications like inhaled corticosteroids as prescribed."),
    ("What are the signs of dehydration?", "Signs include thirst, dry mouth, dark urine, dizziness, and fatigue. Severe dehydration can cause confusion and rapid heartbeat and needs medical attention."),
    ("How do vaccines work to protect the body?", "Vaccines expose the immune system to a harmless piece of a pathogen, training it to produce antibodies so it can respond quickly if the real infection occurs later."),
    ("What is a healthy BMI range for adults?", "A healthy BMI for most adults is between 18.5 and 24.9. BMI is a screening tool and does not account for muscle mass, so it should be interpreted with other health measures."),
    ("How can I manage stress effectively?", "Effective stress management includes regular exercise, adequate sleep, mindfulness or meditation, time in nature, and talking with friends or a professional when stress feels overwhelming."),
    ("What are the symptoms of anemia?", "Common symptoms include fatigue, weakness, pale skin, shortness of breath, and dizziness. Anemia is often caused by iron deficiency and is diagnosed with a blood test."),
]

_FINANCIAL_QA = [
    ("What is a credit score and how is it calculated?", "A credit score is a three-digit number from 300 to 850 that predicts repayment risk. It is calculated from payment history, credit utilization, credit age, new credit, and credit mix."),
    ("How do I build an emergency fund?", "Start by saving one month of essential expenses, then grow to three to six months. Automate transfers to a separate high-yield savings account and treat the fund as untouchable except for true emergencies."),
    ("What is the difference between a mutual fund and an ETF?", "Both pool investor money into diversified portfolios. Mutual funds are bought at end-of-day price and often have higher fees; ETFs trade like stocks throughout the day and usually have lower expense ratios."),
    ("How does compound interest work?", "Compound interest earns interest on both the original principal and previously accumulated interest, so growth accelerates over time. Starting early and reinvesting returns maximizes the effect."),
    ("What is diversification and why does it matter?", "Diversification spreads investments across asset classes, sectors, and geographies so that no single poor performer can dominate the portfolio, reducing overall volatility."),
    ("How do I read a bank statement for fraud?", "Check for unfamiliar transactions, duplicate charges, and round-number debits. Verify merchant names, report anything suspicious to your bank immediately, and monitor statements monthly."),
    ("What is a 401(k) and how does it work?", "A 401(k) is an employer-sponsored retirement account with tax-deferred growth. Contributions reduce taxable income, and many employers match a portion of employee contributions."),
    ("How do I pay off high-interest debt fastest?", "Use the avalanche method: pay minimums on all debts and put extra money toward the highest-interest balance first. This minimizes total interest paid over time."),
    ("What is the difference between a savings account and a CD?", "A savings account offers flexible access with a variable rate, while a certificate of deposit locks money for a fixed term in exchange for a higher guaranteed interest rate."),
    ("How do I evaluate whether a loan is affordable?", "Compare the total cost including interest and fees, check that monthly payments stay under about 36% of gross income, and make sure the loan term matches your ability to repay."),
    ("What is an index fund?", "An index fund passively tracks a market index like the S&P 500, holding the same securities in the same proportions. It offers broad diversification at very low cost."),
    ("How do I protect myself from investment scams?", "Be skeptical of guaranteed high returns, verify firms with regulators, never send money to unverified parties, and remember that legitimate investors never pressure you to act immediately."),
]

_GENERAL_QA = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("How many continents are there on Earth?", "There are seven continents: Africa, Antarctica, Asia, Europe, North America, Oceania (Australia), and South America."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean, covering about a third of the Earth's surface."),
    ("Who wrote the play Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare around 1595."),
    ("What is the boiling point of water at sea level?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level pressure."),
    ("How many bones are in the adult human body?", "The adult human body has 206 bones."),
    ("What is the speed of light in a vacuum?", "The speed of light in a vacuum is approximately 299,792,458 meters per second."),
    ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet because of iron oxide on its surface."),
    ("What is the smallest prime number?", "The smallest prime number is 2, which is also the only even prime number."),
    ("How many minutes are in a week?", "There are 10,080 minutes in a week (7 days x 24 hours x 60 minutes)."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au, from the Latin word aurum."),
    ("Which country has the longest coastline in the world?", "Canada has the longest coastline in the world, at over 202,000 kilometers."),
    ("What is the tallest mountain above sea level?", "Mount Everest is the tallest mountain above sea level at 8,849 meters."),
    ("How many sides does a hexagon have?", "A hexagon has six sides and six angles."),
    ("What is the currency of Japan?", "The currency of Japan is the yen, symbolized by the symbol YEN or the Japanese character for 10,000."),
]


def generate_synthetic_qa(domain: str, rows: int, job_dir: Path, log=print) -> Path:
    """Generate a synthetic instruction-QA dataset for the given domain."""
    pool = {
        "medical": _MEDICAL_QA,
        "finance": _FINANCIAL_QA,
        "legal": _FINANCIAL_QA,  # reuse structured QA as a stand-in
    }.get(domain, _GENERAL_QA)

    rng = random.Random(42)
    records = []
    templates = [
        ("{q}", "{a}"),
        ("Can you explain: {q}", "{a}"),
        ("Please answer: {q}", "{a}"),
        ("I have a question. {q}", "{a}"),
        ("What is the answer to: {q}?", "{a}"),
    ]
    i = 0
    while len(records) < rows:
        q, a = pool[i % len(pool)]
        tpl = templates[i % len(templates)]
        records.append({
            "instruction": tpl[0].format(q=q.rstrip("?").strip()),
            "input": "",
            "output": tpl[1].format(a=a.strip()),
        })
        i += 1
    data_dir = job_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / f"synthetic_{domain}_qa.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"[data] synthetic generator: wrote {len(records)} {domain} QA rows -> {out.name}")
    return out


def generate_synthetic_tabular(domain: str, rows: int, job_dir: Path,
                               task: str = "classification", log=print) -> Path:
    """Generate a synthetic tabular dataset (e.g., diabetes-style)."""
    rng = random.Random(42)
    records = []
    for _ in range(rows):
        age = rng.randint(18, 80)
        bmi = round(rng.gauss(27, 5), 1)
        glucose = round(rng.gauss(110, 35), 1)
        blood_pressure = round(rng.gauss(75, 12), 1)
        insulin = round(max(0, rng.gauss(120, 80)), 1)
        if task == "classification":
            # outcome correlated with glucose + bmi + age
            risk = 0.2 * (glucose - 100) / 35 + 0.25 * (bmi - 25) / 5 + 0.15 * (age - 40) / 20
            outcome = 1 if (risk + rng.gauss(0, 0.5)) > 0.1 else 0
            records.append({"glucose": glucose, "bmi": bmi, "age": age,
                            "blood_pressure": blood_pressure, "insulin": insulin,
                            "outcome": outcome})
        else:
            price = 120 + 0.8 * bmi + 0.5 * age + rng.gauss(0, 20)
            records.append({"glucose": glucose, "bmi": bmi, "age": age,
                            "blood_pressure": blood_pressure, "insulin": insulin,
                            "target_value": round(max(0, price), 2)})
    data_dir = job_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / f"synthetic_{domain}_{task}.csv"
    pd.DataFrame(records).to_csv(out, index=False)
    log(f"[data] synthetic generator: wrote {len(records)} {domain} {task} rows -> {out.name}")
    return out
