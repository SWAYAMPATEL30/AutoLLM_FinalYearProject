"""Unit tests — core engine (intent, hardware, analyzer, decision, RAG, packaging)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.core.analyzer import (estimate_tokens, load_table, profile_dataset,
                               split_dataset)
from app.core.decision_engine import decide
from app.core.hardware_calc import estimate_hardware, is_feasible_local
from app.core.intent_parser import Intent, parse_intent_rules
from app.core.job_registry import create_job, get_job, list_jobs, new_job_id
from app.core.llm_worker import SYSTEM_PROMPT  # standalone worker sanity
from app.package_builder import validate_dockerfile
from app.tracks.rag_pipeline import BM25Index, chunk_text


# ---------------------------------------------------------------------------
# Intent parser (rule fallback)
# ---------------------------------------------------------------------------


class TestIntentRules:
    def test_tabular_classification(self):
        it = parse_intent_rules(
            "Analyze this CSV and build the best model to predict whether a person has diabetes.",
            ["diabetes.csv"])
        assert it.task_type == "classification"
        assert it.paradigm_hint == "auto"
        assert it.search_queries

    def test_medical_faq_size(self):
        it = parse_intent_rules("Create a medical FAQ assistant under 2GB size.", [])
        assert it.domain == "medical"
        assert it.target_size_mb == 2048
        assert it.task_type in ("chat", "instruction_qa")

    def test_cloud_handoff_llama(self):
        it = parse_intent_rules("Fine-tune Llama-3-8B-Instruct on financial fraud QA", [])
        assert it.model_family == "llama-3"
        assert it.model_size_b == 8.0
        assert it.paradigm_hint == "cloud_handoff"
        assert it.domain == "finance"

    def test_from_scratch_zero_training(self):
        it = parse_intent_rules(
            "Build a from-scratch zero-training deterministic QA engine, no pretrained weights", [])
        assert it.paradigm_hint == "from_scratch"
        assert it.zero_training is True

    def test_rag_pdf(self):
        it = parse_intent_rules("Build a Q&A assistant from this document with citations.",
                                ["policy.pdf"])
        assert it.task_type == "rag"

    def test_epochs_extraction(self):
        it = parse_intent_rules("Train for 5 epochs on this data", [])
        assert it.epochs == 5

    def test_intent_validation(self):
        it = Intent(task_type="bogus", paradigm_hint="nope")
        assert it.task_type == "instruction_qa"
        assert it.paradigm_hint == "auto"


# ---------------------------------------------------------------------------
# Hardware gate
# ---------------------------------------------------------------------------


class TestHardware:
    def test_estimate(self):
        hw = estimate_hardware(log=lambda s: None)
        assert hw.cpu_cores >= 1
        assert hw.total_ram_gb > 0
        assert hw.available_ram_gb > 0
        assert hw.device in ("cpu", "cuda")
        assert hw.precision in ("fp32", "fp16", "bf16", "int8")
        assert hw.recommended_batch_size >= 1
        d = hw.to_dict()
        assert "safe_train_ram_gb" in d

    def test_feasibility(self):
        hw = estimate_hardware(log=lambda s: None)
        # 0.5B model should always fit on a 31GB machine
        assert is_feasible_local(hw, 0.5) is True
        # 70B fp32 should not fit without a huge GPU
        if not hw.cuda_available:
            assert is_feasible_local(hw, 70.0) is False


# ---------------------------------------------------------------------------
# Dataset analyzer
# ---------------------------------------------------------------------------


class TestAnalyzer:
    def test_profile_tabular(self, diabetes_csv):
        p = profile_dataset(diabetes_csv, source="upload", log=lambda s: None)
        assert p.schema == "TABULAR_NUMERIC_CATEGORICAL"
        assert p.target_column == "outcome"
        assert p.row_count > 250
        assert 0 <= p.quality_score <= 100
        assert p.missing_value_pct > 0  # we injected missing values
        assert p.duplicate_count > 0    # we injected duplicates
        assert p.class_distribution

    def test_profile_qa(self, medical_qa_jsonl):
        p = profile_dataset(medical_qa_jsonl, source="upload", log=lambda s: None)
        assert p.schema == "INSTRUCTION_QA"
        assert p.row_count == 120
        assert p.avg_token_length > 5

    def test_profile_pdf(self, policy_pdf):
        p = profile_dataset(policy_pdf, source="upload", log=lambda s: None)
        assert p.schema == "DOCUMENT_PDF"
        assert p.row_count >= 3
        assert p.max_token_length > 50

    def test_split_stratified(self, diabetes_csv):
        df = load_table(diabetes_csv)
        train, val, test = split_dataset(df, "outcome", log=lambda s: None)
        assert len(train) + len(val) + len(test) == len(df)
        # class distribution roughly preserved in test
        tr = test["outcome"].value_counts(normalize=True)
        assert 0.2 < tr.max() < 0.8

    def test_token_estimate(self):
        assert estimate_tokens("hello world foo bar") == 5  # 4 words * 1.3 = 5.2 -> 5
        assert estimate_tokens("") == 1


# ---------------------------------------------------------------------------
# Decision engine
# ---------------------------------------------------------------------------


def _hw():
    return estimate_hardware(log=lambda s: None)


class TestDecision:
    def test_tabular_to_classical_ml(self, diabetes_csv):
        p = profile_dataset(diabetes_csv, log=lambda s: None)
        it = parse_intent_rules("predict diabetes from this csv", ["diabetes.csv"])
        d = decide(it, p, _hw(), log=lambda s: None)
        assert d.track == "classical_ml"

    def test_pdf_to_rag(self, policy_pdf):
        p = profile_dataset(policy_pdf, log=lambda s: None)
        it = parse_intent_rules("Build a Q&A assistant from this document with citations.",
                                ["policy.pdf"])
        d = decide(it, p, _hw(), log=lambda s: None)
        assert d.track == "rag_pipeline"

    def test_qa_to_lora(self, medical_qa_jsonl):
        p = profile_dataset(medical_qa_jsonl, log=lambda s: None)
        it = parse_intent_rules("Create a medical FAQ assistant under 2GB size.", [])
        d = decide(it, p, _hw(), log=lambda s: None)
        assert d.track == "qwen_lora"
        assert d.base_model is not None

    def test_large_model_to_cloud(self):
        it = parse_intent_rules("Fine-tune Llama-3-8B-Instruct on financial fraud QA", [])
        d = decide(it, None, _hw(), log=lambda s: None)
        assert d.track == "llm_cloud_handoff"
        assert d.is_feasible_local is False

    def test_mode_override(self, diabetes_csv):
        p = profile_dataset(diabetes_csv, log=lambda s: None)
        it = parse_intent_rules("predict diabetes", ["diabetes.csv"])
        d = decide(it, p, _hw(), mode_override="qwen_lora", log=lambda s: None)
        assert d.track == "qwen_lora"


# ---------------------------------------------------------------------------
# RAG components
# ---------------------------------------------------------------------------


class TestRAG:
    def test_chunking_overlap(self):
        text = ("Paragraph one about leave policy. " * 30 + "\n\n" +
                "Paragraph two about expenses. " * 30 + "\n\n" +
                "Paragraph three about security. " * 30)
        chunks = chunk_text(text, chunk_chars=400, overlap_chars=80)
        assert len(chunks) >= 3
        assert all(c["char_count"] >= 40 for c in chunks)

    def test_bm25_retrieval(self):
        docs = [
            "The employee leave policy grants 20 days of paid annual leave.",
            "Business travel expenses must be submitted within 30 days.",
            "All laptops must use full-disk encryption.",
        ]
        idx = BM25Index().fit(docs)
        hits = idx.search("how many days of paid leave do employees get", top_k=2)
        assert hits[0]["chunk_id"] == 0
        assert hits[0]["score"] > 0


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


class TestPackaging:
    def test_dockerfile_validation(self, tmp_path):
        good = tmp_path / "Dockerfile"
        good.write_text("FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\nCMD [\"python\", \"serve.py\"]\n")
        assert validate_dockerfile(good) == []
        bad = tmp_path / "bad.Dockerfile"
        bad.write_text("RUN echo hi\n")
        problems = validate_dockerfile(bad)
        assert any("FROM" in p for p in problems)
        assert any("CMD" in p for p in problems)


# ---------------------------------------------------------------------------
# Job registry
# ---------------------------------------------------------------------------


class TestJobRegistry:
    def test_create_get_list(self):
        jid = new_job_id()
        create_job(jid, "test prompt", None, ["a.csv"])
        job = get_job(jid)
        assert job is not None
        assert job["prompt"] == "test prompt"
        assert job["status"] == "queued"
        assert jid in [j["job_id"] for j in list_jobs()]
