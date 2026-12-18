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

    def test_wide_schema_compact_fact_sheet(self, tmp_path):
        from app.tracks.autonomous_codegen import _build_contract_prompt, _build_fact_sheet

        cols = {f"col_{i}": (i if i % 2 == 0 else f"cat_{i}") for i in range(80)}
        cols["SalePrice"] = 200000
        rows = [cols.copy() for _ in range(10)]
        csv_path = tmp_path / "wide.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        prof = profile_dataset(csv_path, prompt="predict SalePrice", log=lambda s: None)
        it = parse_intent_rules("predict SalePrice", [str(csv_path)])
        fact_json, _, meta = _build_fact_sheet("predict SalePrice", prof, it, _hw())
        fact_obj = json.loads(fact_json)

        assert len(fact_obj["sample_rows"]) == 1
        assert "columns" not in fact_obj
        assert len(meta["feature_columns"]) == 80
        prompt_txt = _build_contract_prompt(fact_json, meta)
        assert "NUM_COLS" in prompt_txt and "CAT_COLS" in prompt_txt
        assert len(fact_json) < 3500
        assert len(prompt_txt) < 8500

    def test_iterative_optimization_keeps_best_model(self, tmp_path, monkeypatch):
        from app.core import ollama_client
        from app.tracks import autonomous_codegen

        csv_path = tmp_path / "opt.csv"
        pd.DataFrame({
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        }).to_csv(csv_path, index=False)
        prof = profile_dataset(csv_path, prompt="predict continuous target y regression", log=lambda s: None)
        it = parse_intent_rules("predict continuous target y regression", [str(csv_path)])
        it.task_type = "regression"

        def _reply(tag: str, r2_val: float, rmse_val: float) -> str:
            return (
                "```python\n"
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.pipeline import Pipeline\n"
                f"# {tag}\n"
                "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
                "    pipe = Pipeline([('reg', Ridge())])\n"
                "    pipe.fit(train_df[feature_cols], train_df[target_col])\n"
                f"    return pipe, {{'r2': {r2_val}, 'rmse': {rmse_val}, 'mae': 1.0}}\n"
                "```\n"
            )

        calls = iter([
            _reply("iter_initial", 0.65, 10.0),
            _reply("iter_round1_winner", 0.91, 2.0),
            _reply("iter_round2_worse StackingRegressor", 0.40, 25.0),
        ])
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: True)
        monkeypatch.setattr(ollama_client, "chat", lambda *a, **kw: next(calls))

        res = autonomous_codegen.run(
            tmp_path / "job_opt", prof, it, _hw(),
            prompt="predict y", improve_rounds=2, log=lambda s: None,
        )
        assert res.metrics["r2"] == 0.91
        assert res.metrics["codegen_iterations"] == 3
        assert [h["status"] for h in res.optimization_history] == ["improved", "kept_best"]
        assert "iter_round1_winner" in Path(res.model_files["custom_model.py"]).read_text(encoding="utf-8")
        assert (tmp_path / "job_opt" / "iterations" / "custom_model_iter0.py").exists()
        assert (tmp_path / "job_opt" / "iterations" / "custom_model_iter1.py").exists()
        assert (tmp_path / "job_opt" / "iterations" / "custom_model_iter2.py").exists()
        info = autonomous_codegen._inspect_model_code(
            "def engineer_features(df):\n    out = df.copy()\n    out['TotalSF'] = 1\n    return out\n"
            "m = StackingRegressor([])"
        )
        assert info["models"] == ["StackingRegressor"] and info["features"] == ["TotalSF"]

    def test_prompt_strategy_covers_stacking_and_all_tasks(self):
        from app.tracks.autonomous_codegen import _build_optimize_prompt, _task_ml_strategy

        clf_meta = {
            "intent_task": "classification",
            "row_count": 3000,
            "class_imbalance_ratio": 5.0,
            "numeric_columns": ["a", "b"],
            "categorical_columns": ["c"],
            "installed_packages": ["scikit-learn", "xgboost"],
        }
        clf_strat = _task_ml_strategy(clf_meta)
        assert "StackingClassifier" in clf_strat and "class_weight='balanced'" in clf_strat and "xgboost" in clf_strat
        assert "max_depth" in clf_strat and "min_samples_leaf" in clf_strat

        reg_strat = _task_ml_strategy({**clf_meta, "intent_task": "regression"})
        assert "StackingRegressor" in reg_strat and "TransformedTargetRegressor" in reg_strat and "l2_regularization" in reg_strat

        clu_strat = _task_ml_strategy({**clf_meta, "intent_task": "clustering"})
        assert "KMeans" in clu_strat and "GaussianMixture" in clu_strat and "silhouette_score" in clu_strat

        opt_p = _build_optimize_prompt("predict y", clf_meta, "def build_and_train(): pass", {"f1": 0.8}, 2, 2)
        assert "Stacking" in opt_p and "train_score" in opt_p

    def test_diag_hint_resolves_sklearn_imports_and_pipeline_bugs(self):
        from app.tracks.autonomous_codegen import _build_contract_prompt, _diag_hint

        h_name = _diag_hint("NameError: name 'HistGradientBoostingRegressor' is not defined")
        assert "from sklearn.ensemble import HistGradientBoostingRegressor" in h_name
        assert "never `import HistGradientBoostingRegressor`" in h_name

        h_mod = _diag_hint("ModuleNotFoundError: No module named 'HistGradientBoostingRegressor'")
        assert "from sklearn.ensemble import HistGradientBoostingRegressor" in h_mod

        h_pipe = _diag_hint("TypeError: 'Bunch' object does not support item assignment: pipe.named_steps['model'] = reg")
        assert "fresh `pipe = Pipeline" in h_pipe

        p_reg = _build_contract_prompt("{}", {"intent_task": "regression", "numeric_columns": ["a"], "categorical_columns": []})
        assert "from sklearn.ensemble import RandomForestRegressor" in p_reg
        assert "HistGradientBoostingRegressor" in p_reg

    def test_ast_missing_imports_and_same_error_retry_counter(self, tmp_path, monkeypatch):
        from app.core import ollama_client
        from app.tracks import autonomous_codegen

        # 1. AST scanner flags ALL missing imports in one shot
        bad_code = (
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    models = [SVR(), Ridge(), ElasticNet(), TransformedTargetRegressor(regressor=Ridge())]\n"
            "    return models\n"
        )
        hint = autonomous_codegen._diag_hint("NameError: name 'SVR' is not defined", bad_code)
        for imp in (
            "from sklearn.svm import SVR",
            "from sklearn.linear_model import Ridge",
            "from sklearn.linear_model import ElasticNet",
            "from sklearn.compose import TransformedTargetRegressor",
        ):
            assert imp in hint

        # 2. Retry limit counts REPEATED identical errors, NOT distinct progressing errors
        csv_path = tmp_path / "retry.csv"
        pd.DataFrame({"f1": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85], "label": [0, 0, 1, 1, 0, 1]}).to_csv(csv_path, index=False)
        prof = profile_dataset(csv_path, prompt="predict label", log=lambda s: None)
        it = parse_intent_rules("predict label", [str(csv_path)])

        def _err_reply(err_stmt: str) -> str:
            return (
                "```python\n"
                "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
                f"    {err_stmt}\n"
                "```\n"
            )

        ok_reply = (
            "```python\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    clf = LogisticRegression().fit(train_df[feature_cols], train_df[target_col])\n"
            "    return clf, {'accuracy': float(clf.score(val_df[feature_cols], val_df[target_col])), 'f1': 1.0}\n"
            "```\n"
        )
        # 3 distinct errors followed by success must pass even with max_attempts=2!
        calls = iter([
            _err_reply("raise NameError(\"name 'SVR' is not defined\")"),
            _err_reply("raise NameError(\"name 'Ridge' is not defined\")"),
            _err_reply("raise NameError(\"name 'ElasticNet' is not defined\")"),
            ok_reply,
        ])
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: True)
        monkeypatch.setattr(ollama_client, "chat", lambda *a, **kw: next(calls))

        res = autonomous_codegen.run(
            tmp_path / "job_distinct", prof, it, _hw(),
            prompt="predict label", max_attempts=2, improve_rounds=0, log=lambda s: None,
        )
        assert res.attempts == 4 and res.repaired is True

        # Repeating the SAME error twice must fail at step 2 when max_attempts=2
        same_calls = iter([
            _err_reply("raise ValueError('identical persistent failure')"),
            _err_reply("raise ValueError('identical persistent failure')"),
        ])
        monkeypatch.setattr(ollama_client, "chat", lambda *a, **kw: next(same_calls))
        with pytest.raises(RuntimeError, match="2 repeated attempts"):
            autonomous_codegen.run(
                tmp_path / "job_repeat", prof, it, _hw(),
                prompt="predict label", max_attempts=2, improve_rounds=0, log=lambda s: None,
            )

    def test_verified_imports_and_optimize_inline_repair(self, tmp_path, monkeypatch):
        from app.core import ollama_client
        from app.tracks import autonomous_codegen

        clf_imp = autonomous_codegen._verified_import_block("classification", ["xgboost", "lightgbm"])
        for sym in ("SVC", "MLPClassifier", "KNeighborsClassifier", "XGBClassifier", "LGBMClassifier", "StackingClassifier"):
            assert sym in clf_imp

        reg_imp = autonomous_codegen._verified_import_block("regression", ["xgboost", "lightgbm"])
        for sym in ("SVR", "MLPRegressor", "KNeighborsRegressor", "XGBRegressor", "LGBMRegressor", "StackingRegressor"):
            assert sym in reg_imp

        assert "does NOT accept `subsample`" in autonomous_codegen._diag_hint(
            "TypeError: HistGradientBoostingClassifier.__init__() got an unexpected keyword argument 'subsample'"
        )

        # Inline repair rescues an optimization round that initially fails with NameError: SVC
        csv_path = tmp_path / "opt_repair.csv"
        pd.DataFrame({"f1": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85], "label": [0, 0, 1, 1, 0, 1]}).to_csv(csv_path, index=False)
        prof = profile_dataset(csv_path, prompt="predict label", log=lambda s: None)
        it = parse_intent_rules("predict label", [str(csv_path)])

        iter0_ok = (
            "```python\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    clf = LogisticRegression().fit(train_df[feature_cols], train_df[target_col])\n"
            "    return clf, {'accuracy': 0.70, 'f1': 0.70}\n"
            "```\n"
        )
        iter1_broken = (
            "```python\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    clf = SVC(probability=True).fit(train_df[feature_cols], train_df[target_col])\n"
            "    return clf, {'accuracy': 0.90, 'f1': 0.90}\n"
            "```\n"
        )
        iter1_fixed = (
            "```python\n"
            "from sklearn.svm import SVC\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    clf = SVC(probability=True).fit(train_df[feature_cols], train_df[target_col])\n"
            "    return clf, {'accuracy': 0.90, 'f1': 0.90}\n"
            "```\n"
        )
        calls = iter([iter0_ok, iter1_broken, iter1_fixed])
        monkeypatch.setattr(ollama_client, "is_ollama_available", lambda: True)
        monkeypatch.setattr(ollama_client, "chat", lambda *a, **kw: next(calls))

        res = autonomous_codegen.run(
            tmp_path / "job_opt_fix", prof, it, _hw(),
            prompt="predict label", improve_rounds=1, log=lambda s: None,
        )
        assert res.metrics["accuracy"] == 0.90
        assert res.optimization_history[0]["status"] == "improved"

        # Verbatim echo in optimize round triggers correction nudge & skips redundant execution if unchanged
        echo_calls = iter([iter0_ok, iter0_ok, iter0_ok])
        monkeypatch.setattr(ollama_client, "chat", lambda *a, **kw: next(echo_calls))
        res_echo = autonomous_codegen.run(
            tmp_path / "job_opt_echo", prof, it, _hw(),
            prompt="predict label", improve_rounds=1, log=lambda s: None,
        )
        assert res_echo.optimization_history[0]["status"] == "unchanged"

    def test_llama_server_routing_and_ollama_fallback(self, monkeypatch):
        import urllib.request
        from app.core import ollama_client

        class _Resp:
            def __init__(self, body: dict):
                self.status = 200
                self._raw = json.dumps(body).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        seen_urls = []

        def fake_urlopen(req, timeout=0):
            url = req.full_url
            seen_urls.append(url)
            if url.endswith("/health"):
                return _Resp({"status": "ok"})
            if url.endswith("/v1/chat/completions"):
                return _Resp({"choices": [{"message": {"content": "from_llama_server"}}]})
            if url.endswith("/api/chat"):
                return _Resp({"message": {"content": "from_ollama"}})
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert ollama_client.is_ollama_available() is True
        assert ollama_client.chat([{"role": "user", "content": "hi"}]) == "from_llama_server"
        assert any(u.endswith("/v1/chat/completions") for u in seen_urls)

        # When llama-server is down, fall back seamlessly to Ollama /api/chat
        seen_urls.clear()
        monkeypatch.setattr(ollama_client, "_is_llama_server_available", lambda *a, **kw: False)
        assert ollama_client.chat([{"role": "user", "content": "hi"}]) == "from_ollama"
        assert seen_urls == [f"{ollama_client.OLLAMA_URL}/api/chat"]

    def test_v4_diag_hints_and_stdout_candidate_error_capture(self, tmp_path):
        from app.tracks import autonomous_codegen

        imports = autonomous_codegen._verified_import_block("classification")
        assert "import numpy as np" in imports
        assert "import pandas as pd" in imports

        hint_cf = autonomous_codegen._diag_hint(
            "AttributeError: 'float' object has no attribute 'dtype'",
            code="x = out['a'].combine_first(0.0)",
        )
        assert ".fillna(0.0)" in hint_cf
        assert "combine_first" in hint_cf

        hint_all = autonomous_codegen._diag_hint(
            "ValueError: All candidate estimators failed",
            code="y = pd.to_numeric(train_df[target_col], errors='coerce').fillna(0.0)",
            task_type="classification",
        )
        assert "pd.to_numeric" in hint_all
        assert "best_pipe" in hint_all

        hint_str = autonomous_codegen._diag_hint(
            "AttributeError: 'str' object has no attribute 'predict'",
            code="best_pipe = 'Ridge'",
        )
        assert "fitted `Pipeline`" in hint_str

        hint_cw = autonomous_codegen._diag_hint(
            "TypeError: GradientBoostingClassifier.__init__() got an unexpected keyword argument 'class_weight'"
        )
        assert "do NOT accept `class_weight`" in hint_cw

        # Deterministic missing-import injection rescues missing sklearn symbols (e.g. KNeighborsClassifier) on Attempt 1
        src_missing = (
            '"""Docstring."""\n'
            "from __future__ import annotations\n"
            "def build_and_train(train_df, val_df, feature_cols, target_col):\n"
            "    m1 = KNeighborsClassifier(n_neighbors=5)\n"
            "    m2 = GradientBoostingClassifier(random_state=42)\n"
            "    _ = accuracy_score([1], [1]) + f1_score([1], [1])\n"
            "    return m1, {'accuracy': 1.0, 'f1': 1.0}\n"
        )
        patched_src, injected = autonomous_codegen._inject_missing_known_imports(src_missing)
        assert "from sklearn.neighbors import KNeighborsClassifier" in injected
        assert "from sklearn.ensemble import GradientBoostingClassifier" in injected
        assert "from sklearn.metrics import accuracy_score" in injected
        assert "from sklearn.metrics import f1_score" in injected
        assert patched_src.index("from __future__ import annotations") < patched_src.index("from sklearn.neighbors import KNeighborsClassifier")
        compile(patched_src, "<patched>", "exec")

        # Truncated SyntaxError triggers concise codegen hint and generation cap >= 3500 tokens
        hint_trunc = autonomous_codegen._diag_hint("SyntaxError: '{' was never closed")
        assert "truncated mid-statement" in hint_trunc
        assert autonomous_codegen._CODEGEN_MAX_TOKENS >= 3500

        # Verify _execute_and_verify surfaces [candidate] skipped stdout lines alongside stderr traceback
        art_dir = tmp_path / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        custom_path = art_dir / "custom_model.py"
        train_path = tmp_path / "train_custom.py"
        infer_path = art_dir / "infer_custom.py"
        metrics_path = art_dir / "metrics.json"
        custom_code = "def build_and_train(train_df, val_df, feature_cols, target_col):\n    return None, {}\n"
        train_path.write_text(
            "import sys\n"
            "print(\"[candidate] LR: skipped ('float' object has no attribute 'dtype')\")\n"
            "raise ValueError('All candidate estimators failed')\n",
            encoding="utf-8",
        )
        ok, _, _, _, err = autonomous_codegen._execute_and_verify(
            custom_code, custom_path, train_path, infer_path, metrics_path,
            tmp_path, art_dir, {}, "attempt 1", log=lambda s: None,
        )
        assert not ok
        assert "Candidate errors from stdout:" in err
        assert "'float' object has no attribute 'dtype'" in err
        assert "All candidate estimators failed" in err
