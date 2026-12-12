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
from app.core.intent_parser import (Intent, extract_schema_targets,
                                    match_column_in_prompt, parse_intent_rules)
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


# ---------------------------------------------------------------------------
# Schema grounding + Autonomous Code-Gen
# ---------------------------------------------------------------------------


class TestAutonomousCodeGen:
    def test_match_column_and_fallback_grounding(self, tmp_path, monkeypatch):
        from app.core import ollama_client
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: False)

        cols = ["CustomerID", "Age", "Amount", "ItemPurchased"]
        assert match_column_in_prompt(
            "build a model to predict itempurchased from customer data", cols
        ) == "ItemPurchased"

        target, drops, _ = extract_schema_targets(
            "predict itempurchased for each customer",
            {"CustomerID": "numeric", "Age": "numeric", "Amount": "numeric", "ItemPurchased": "categorical"},
            [{"CustomerID": 1001 + i, "Age": 20 + i, "Amount": 50.0 + i, "ItemPurchased": "Shoes"} for i in range(5)],
            {"CustomerID": 100, "Age": 15, "Amount": 80, "ItemPurchased": 5},
            100,
        )
        assert target == "ItemPurchased"
        assert "CustomerID" in drops

        csv_path = tmp_path / "store.csv"
        pd.DataFrame({
            "CustomerID": [f"CUST-{1000+i}" for i in range(20)],
            "Age": [20 + (i % 10) for i in range(20)],
            "Amount": [10.0 + i for i in range(20)],
            "ItemPurchased": ["Shirt" if i % 2 == 0 else "Shoes" for i in range(20)],
        }).to_csv(csv_path, index=False)

        prof = profile_dataset(csv_path, prompt="predict itempurchased", log=lambda s: None)
        assert prof.target_column == "ItemPurchased"
        assert "CustomerID" in prof.drop_columns
        assert "CustomerID" not in prof.feature_columns

    def test_decision_routes_to_autonomous_codegen(self, diabetes_csv):
        p = profile_dataset(diabetes_csv, log=lambda s: None)
        it = parse_intent_rules("predict diabetes", ["diabetes.csv"])
        d_override = decide(it, p, _hw(), mode_override="autonomous_codegen", log=lambda s: None)
        assert d_override.track == "autonomous_codegen"

        it_cluster = parse_intent_rules("segment customers using k-means clustering", ["diabetes.csv"])
        d_cluster = decide(it_cluster, p, _hw(), log=lambda s: None)
        assert d_cluster.track == "autonomous_codegen"

    def test_self_repair_loop_and_export(self, tmp_path, monkeypatch):
        from app.core import ollama_client
        from app.package_builder import build_export
        from app.tracks import autonomous_codegen

        csv_path = tmp_path / "mini.csv"
        pd.DataFrame({
            "f1": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.05, 0.95],
            "label": [0, 0, 1, 1, 0, 1, 0, 1],
        }).to_csv(csv_path, index=False)
        prof = profile_dataset(csv_path, prompt="predict label", log=lambda s: None)
        it = parse_intent_rules("predict label", [str(csv_path)])

        broken_reply = (
            "```python\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    raise ValueError('simulated training bug')\n"
            "```\n"
        )
        repaired_reply = (
            "```python\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import FunctionTransformer\n"
            "def double_feat(df):\n"
            "    out = df.copy()\n"
            "    out['f1'] = out['f1'] * 2.0\n"
            "    return out\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    pipe = Pipeline([\n"
            "        ('fe', FunctionTransformer(double_feat, validate=False)),\n"
            "        ('clf', LogisticRegression()),\n"
            "    ])\n"
            "    pipe.fit(train_df[feature_cols], train_df[target_col])\n"
            "    acc = float(pipe.score(val_df[feature_cols], val_df[target_col]))\n"
            "    return pipe, {'accuracy': acc}\n"
            "```\n"
        )
        calls = iter([broken_reply, repaired_reply])
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: True)
        monkeypatch.setattr(ollama_client, "chat", lambda *a, **kw: next(calls))

        job_dir = tmp_path / "job"
        res = autonomous_codegen.run(job_dir, prof, it, _hw(), prompt="predict label", max_attempts=3, log=lambda s: None)
        assert res.attempts == 2
        assert res.repaired is True
        assert len(res.repair_history) == 1
        assert "simulated training bug" in res.repair_history[0]["error"]
        assert "infer_custom.py" in res.model_files
        assert "custom_model.py" in res.model_files
        assert res.sample_prediction["prediction"] in (0, 1)

        decision = decide(it, prof, _hw(), mode_override="autonomous_codegen", log=lambda s: None)
        artifacts = {
            "files": res.model_files,
            "codegen_model": ollama_client.OLLAMA_MODEL,
            "target_column": prof.target_column,
            "feature_columns": prof.feature_columns,
            "sample_features": res.sample_payload,
        }
        export_dir = build_export(
            job_dir, "jobtest", "predict label", "autonomous_codegen", None,
            decision, prof, res.metrics, artifacts, log=lambda s: None,
        )
        assert (export_dir / "serve.py").exists()
        assert (export_dir / "run_cli.py").exists()
        assert (export_dir / "infer_custom.py").exists()
        assert (export_dir / "custom_model.py").exists()
        assert (export_dir / "model_meta.json").exists()
        meta = json.loads((export_dir / "model_meta.json").read_text(encoding="utf-8"))
        assert meta["track"] == "autonomous_codegen"
        assert meta["codegen_model"] == ollama_client.OLLAMA_MODEL

    def test_drop_guard_and_no_regression_oversampling(self, tmp_path, monkeypatch):
        from app.core import ollama_client
        from app.core.analyzer import save_splits

        # 1. Verify LLM trying to over-drop real features gets filtered to IDs only
        monkeypatch.setattr("app.core.intent_parser.test_mode", lambda: False)
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: True)
        monkeypatch.setattr(
            ollama_client,
            "chat",
            lambda *a, **kw: json.dumps({
                "target_column": "arr_delay",
                "drop_columns": ["id", "dep_delay", "distance", "air_time", "carrier"],
                "task_hint": "regression",
            }),
        )
        t, drops, task = extract_schema_targets(
            "predict arr_delay",
            {"id": "numeric", "dep_delay": "numeric", "distance": "numeric", "air_time": "numeric", "carrier": "categorical", "arr_delay": "numeric"},
            [],
            {"id": 100, "dep_delay": 40, "distance": 30, "air_time": 45, "carrier": 5, "arr_delay": 55},
            100,
        )
        assert t == "arr_delay"
        assert drops == ["id"]
        assert task == "regression"

        # 2. Verify continuous numeric regression target is NOT oversampled
        csv_path = tmp_path / "reg.csv"
        df = pd.DataFrame({
            "dep_delay": list(range(60)),
            "distance": [100 + i * 5 for i in range(60)],
            "arr_delay": [float(i) for i in range(55)] + [0.0, 0.0, 0.0, 0.0, 0.0],
        })
        df.to_csv(csv_path, index=False)
        prof = profile_dataset(csv_path, prompt="predict arr_delay", log=lambda s: None)
        assert prof.class_imbalance_ratio == 1.0
        job_dir = tmp_path / "reg_job"
        save_splits(prof, df, "arr_delay", job_dir, log=lambda s: None, task_type="regression")
        assert prof.train_rows < 60  # never inflated by classification oversampling

    def test_ollama_error_surfacing_and_timeout(self, tmp_path, monkeypatch):
        import urllib.error
        import urllib.request
        from app.core import ollama_client
        from app.tracks import autonomous_codegen

        def raise_timeout(*args, **kwargs):
            raise TimeoutError("timed out")

        monkeypatch.setattr(urllib.request, "urlopen", raise_timeout)
        assert ollama_client.chat([{"role": "user", "content": "hi"}], timeout=600) is None
        assert "timed out after 600s" in (ollama_client.get_last_error() or "")

        def raise_url_timeout(*args, **kwargs):
            raise urllib.error.URLError(TimeoutError("The read operation timed out"))

        monkeypatch.setattr(urllib.request, "urlopen", raise_url_timeout)
        assert ollama_client.chat([{"role": "user", "content": "hi"}], timeout=600) is None
        assert "timed out after 600s" in (ollama_client.get_last_error() or "")

        def raise_http_err(*args, **kwargs):
            raise urllib.error.HTTPError("http://127.0.0.1:11434/api/chat", 500, "Internal Server Error", {}, None)

        monkeypatch.setattr(urllib.request, "urlopen", raise_http_err)
        assert ollama_client.chat([{"role": "user", "content": "hi"}], timeout=600) is None
        assert "Ollama HTTP 500" in (ollama_client.get_last_error() or "")

        # autonomous_codegen surfaces Ollama's real timeout reason and passes timeout=600
        seen_timeouts = []
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: True)

        def fake_chat(*args, **kwargs):
            seen_timeouts.append(kwargs.get("timeout"))
            ollama_client._set_last_error("autollm-coder-7b timed out after 600s.")
            return None

        monkeypatch.setattr(ollama_client, "chat", fake_chat)

        csv_path = tmp_path / "toy.csv"
        pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, 0, 1]}).to_csv(csv_path, index=False)
        prof = profile_dataset(csv_path, prompt="predict y", log=lambda s: None)
        it = parse_intent_rules("predict y", [str(csv_path)])

        with pytest.raises(RuntimeError, match="timed out after 600s"):
            autonomous_codegen.run(tmp_path / "job_timeout", prof, it, _hw(), prompt="predict y", log=lambda s: None)
        assert seen_timeouts == [600]
