"""End-to-end test matrix — the 6 mandatory test cases.

Each test runs the FULL 6-stage pipeline (intent -> hardware -> data ->
decision -> train -> package) in-process, then verifies the exported bundle
boots and serves real inference.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from app.core import job_registry
from app.core.config import JOBS_DIR
from app.orchestrator import Orchestrator

PROMPT_1 = "Analyze this CSV and build the best model to predict whether a person has diabetes."
PROMPT_2 = "Create a medical FAQ assistant under 2GB size."
PROMPT_3A = ("Build a from-scratch zero-training deterministic QA engine with no pretrained "
             "weights — pure code, retrieval grounded, no training delay.")
PROMPT_3B = "Train a from-scratch neural language model (MiniGPT) with a custom BPE tokenizer on this corpus."
PROMPT_4 = "Build a Q&A assistant from this document with citations."
PROMPT_5 = "Fine-tune Llama-3-8B-Instruct on financial fraud QA"


def run_pipeline(prompt: str, files: list[Path], mode: str | None = None) -> tuple[dict, list[str]]:
    """Run the full orchestrator pipeline; return (job, logs)."""
    job_id = job_registry.new_job_id()
    job_registry.create_job(job_id, prompt, mode, [f.name for f in files])
    logs: list[str] = []
    orch = Orchestrator(job_id, prompt, mode, files, log=logs.append)
    orch.run()
    job = job_registry.get_job(job_id)
    return job, logs


def wait_http(url: str, timeout_s: float, interval: float = 2.0) -> int | None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=4) as r:
                return r.status
        except Exception:
            time.sleep(interval)
    return None


def post_json(url: str, payload: dict, timeout: float = 600.0) -> tuple[int | None, dict]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except Exception as exc:
        return None, {"error": str(exc)}


def boot_serve(export: Path, port: int, health_timeout: float = 240.0):
    """Boot export/serve.py on `port`; return (proc, health_status)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = ""
    env["PORT"] = str(port)
    proc = subprocess.Popen(
        [sys.executable, str(export / "serve.py")],
        cwd=str(export), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    status = wait_http(f"http://127.0.0.1:{port}/health", health_timeout)
    return proc, status


def stop(proc):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()


# ===========================================================================
# Test Case 1 — Classical Tabular ML (uploaded CSV)
# ===========================================================================


class Test1TabularML:
    def test_full_pipeline(self, diabetes_csv):
        job, logs = run_pipeline(PROMPT_1, [diabetes_csv])
        assert job["status"] == "completed", f"job failed: {job.get('error')}\n{''.join(logs[-40:])}"

        # Profiler detected the right schema + handled missing values
        prof = job["profile"]
        assert prof["schema"] == "TABULAR_NUMERIC_CATEGORICAL"
        assert prof["target_column"] == "outcome"
        assert prof["missing_value_pct"] > 0
        assert prof["duplicate_count"] > 0
        assert 0 < prof["quality_score"] <= 100
        assert prof["train_rows"] > 0 and prof["test_rows"] > 0

        # Decision: classical ML
        assert job["decision"]["track"] == "classical_ml"

        # Trained + compared models, picked a winner, reported metrics
        m = job["metrics"]
        assert m["winner"] in ("LogisticRegression", "RandomForest", "GradientBoosting")
        assert m["accuracy"] > 0.7
        assert m["f1"] > 0.6
        assert "cv_scores" in m and len(m["cv_scores"]) >= 2
        assert m["feature_importance"]

        # Export artifacts
        export = JOBS_DIR / job["job_id"] / "export"
        assert (export / "model.pkl").exists()
        assert (export / "serve.py").exists()
        assert (export / "Dockerfile").exists()
        assert (export / "recipe.yaml").exists()
        assert (export / "eval_report.json").exists()
        assert (export / "MODEL_CARD.md").exists()
        assert (JOBS_DIR / job["job_id"] / f"automodel-{job['job_id']}.zip").exists()

        # Real prediction on /predict from the booted export
        proc, status = boot_serve(export, 8931)
        try:
            assert status == 200, "export /health did not return 200"
            code, body = post_json("http://127.0.0.1:8931/predict", {
                "features": {"glucose": 180, "bmi": 36.5, "age": 55,
                             "blood_pressure": 82, "insulin": 120}})
            assert code == 200, body
            assert "prediction" in body
            assert body["prediction"] in (0, 1)
            if body.get("probabilities"):
                assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02
        finally:
            stop(proc)

    def test_low_risk_prediction(self, diabetes_csv):
        job, _ = run_pipeline(PROMPT_1, [diabetes_csv])
        export = JOBS_DIR / job["job_id"] / "export"
        proc, status = boot_serve(export, 8932)
        try:
            assert status == 200
            code, body = post_json("http://127.0.0.1:8932/predict", {
                "features": {"glucose": 75, "bmi": 21.0, "age": 25,
                             "blood_pressure": 68, "insulin": 30}})
            assert code == 200
            assert body["prediction"] in (0, 1)
        finally:
            stop(proc)


# ===========================================================================
# Test Case 2 — Fine-Tuned SLM (qwen_lora)
# ===========================================================================


class Test2QwenLoRA:
    def test_full_pipeline(self, medical_qa_jsonl):
        job, logs = run_pipeline(PROMPT_2, [medical_qa_jsonl])
        assert job["status"] == "completed", f"job failed: {job.get('error')}\n{''.join(logs[-40:])}"

        # Intent parsed (Qwen 2.5 or rules)
        it = job["intent"]
        assert it["domain"] == "medical"
        assert it["target_size_mb"] == 2048
        assert it["source"] in ("qwen2.5", "rules")

        # Dataset profiled + cleaned
        prof = job["profile"]
        assert prof["schema"] == "INSTRUCTION_QA"
        assert prof["row_count"] >= 120
        assert prof["train_rows"] > 0 and prof["test_rows"] > 0

        # Decision: qwen_lora with a base model
        dec = job["decision"]
        assert dec["track"] == "qwen_lora"
        assert dec["base_model"].startswith("Qwen/Qwen2.5")

        # LoRA trained with real loss tracking
        m = job["metrics"]
        assert m["best_val_loss"] > 0
        assert m["train_loss"] and m["val_loss"]
        assert m["epochs_run"] >= 1

        # Baseline vs fine-tuned evaluation
        cmp_ = m["baseline_vs_fine_tuned"]
        for key in ("rouge_l", "perplexity", "coherence", "domain_fidelity_rate", "token_latency_ms"):
            assert key in cmp_["baseline"]
            assert key in cmp_["fine_tuned"]
        assert "failure_mode_resolution" in cmp_["improvement"]
        assert cmp_["fine_tuned"]["rouge_l"] >= cmp_["baseline"]["rouge_l"] - 0.15

        # Adapter exported
        export = JOBS_DIR / job["job_id"] / "export"
        assert (export / "adapter" / "adapter_model.safetensors").exists()
        assert (export / "tokenizer" / "tokenizer.json").exists()
        assert (export / "serve.py").exists()

        # Real medical answer on /generate from the booted export
        proc, status = boot_serve(export, 8933, health_timeout=300)
        try:
            assert status == 200, "export /health did not return 200"
            code, body = post_json("http://127.0.0.1:8933/generate", {
                "prompt": "What are the common symptoms of type 2 diabetes?",
                "max_new_tokens": 120})
            assert code == 200, body
            assert len(body["response"]) > 20
            assert body["tokens_generated"] > 0
        finally:
            stop(proc)


# ===========================================================================
# Test Case 3 — From-Scratch Mode (both sub-modes)
# ===========================================================================


class Test3FromScratch:
    def test_3a_pure_code_zero_training(self, medical_qa_jsonl):
        job, logs = run_pipeline(PROMPT_3A, [medical_qa_jsonl])
        assert job["status"] == "completed", f"job failed: {job.get('error')}\n{''.join(logs[-40:])}"
        dec = job["decision"]
        assert dec["track"] == "from_scratch"
        assert dec["sub_mode"] == "pure_code"

        m = job["metrics"]
        assert m["training_seconds"] == 0.0  # zero training delay
        assert m["kb_size"] >= 120
        assert m["self_test"]["response"]

        export = JOBS_DIR / job["job_id"] / "export"
        assert (export / "serve.py").exists()
        assert (export / "kb.jsonl").exists()
        assert (export / "Dockerfile").exists()

        # Responds to queries
        proc, status = boot_serve(export, 8934)
        try:
            assert status == 200
            code, body = post_json("http://127.0.0.1:8934/generate", {
                "prompt": "How often should an adult get a blood pressure check?"})
            assert code == 200, body
            assert len(body["response"]) > 20
            assert body["sources"]
        finally:
            stop(proc)

    def test_3b_scratch_minigpt_bpe(self, corpus_txt):
        job, logs = run_pipeline(PROMPT_3B, [corpus_txt])
        assert job["status"] == "completed", f"job failed: {job.get('error')}\n{''.join(logs[-40:])}"
        dec = job["decision"]
        assert dec["track"] == "from_scratch"
        assert dec["sub_mode"] == "scratch_slm"

        m = job["metrics"]
        assert m["best_val_loss"] > 0
        assert m["params_m"] > 0
        assert m["training_seconds"] > 0
        assert m["train_loss"] and m["val_loss"]

        export = JOBS_DIR / job["job_id"] / "export"
        assert (export / "model.pt").exists()
        assert (export / "tokenizer.json").exists()
        assert (export / "serve.py").exists()

        # Responds to queries
        proc, status = boot_serve(export, 8935)
        try:
            assert status == 200
            code, body = post_json("http://127.0.0.1:8935/generate", {
                "prompt": "What is the capital of France?", "max_new_tokens": 32})
            assert code == 200, body
            assert "response" in body
        finally:
            stop(proc)


# ===========================================================================
# Test Case 4 — PDF / Document RAG Assistant
# ===========================================================================


class Test4RAG:
    def test_full_pipeline(self, policy_pdf):
        job, logs = run_pipeline(PROMPT_4, [policy_pdf])
        assert job["status"] == "completed", f"job failed: {job.get('error')}\n{''.join(logs[-40:])}"

        prof = job["profile"]
        assert prof["schema"] == "DOCUMENT_PDF"
        assert prof["row_count"] >= 3

        assert job["decision"]["track"] == "rag_pipeline"

        m = job["metrics"]
        assert m["n_chunks"] >= 5
        assert m["sample_qa"]
        # Grounded citations present
        for qa in m["sample_qa"]:
            assert qa["citations"]
            assert qa["answer"]

        export = JOBS_DIR / job["job_id"] / "export"
        assert (export / "chunks.jsonl").exists()
        assert (export / "serve.py").exists()

        # Answers with grounded citations from the booted export
        proc, status = boot_serve(export, 8936, health_timeout=300)
        try:
            assert status == 200
            code, body = post_json("http://127.0.0.1:8936/generate", {
                "prompt": "How many days of paid annual leave do employees get?"})
            assert code == 200, body
            assert len(body["response"]) > 20
            assert body["citations"], "RAG answer must include citations"
            # Grounded: the answer/citations should reference the leave policy
            blob = (body["response"] + " ".join(c["excerpt"] for c in body["citations"])).lower()
            assert "leave" in blob
        finally:
            stop(proc)


# ===========================================================================
# Test Case 5 — Large LLM Cloud-GPU Handoff
# ===========================================================================


class Test5CloudHandoff:
    def test_full_pipeline(self, tmp_path):
        # Financial fraud QA dataset (jsonl)
        fraud_qa = tmp_path / "fraud_qa.jsonl"
        rows = [
            {"instruction": "What are the red flags of credit card fraud?",
             "input": "", "output": "Red flags include unusual transaction amounts, rapid purchases in different locations, and repeated declined transactions."},
            {"instruction": "How does velocity-based fraud detection work?",
             "input": "", "output": "Velocity checks flag accounts with too many transactions in a short window, which is a common automated fraud control."},
            {"instruction": "What is a chargeback and when does it happen?",
             "input": "", "output": "A chargeback is a reversal of a credit card transaction initiated by the cardholder's bank, often due to fraud or disputes."},
            {"instruction": "How do banks use machine learning for fraud detection?",
             "input": "", "output": "Banks train models on historical transactions to score each new transaction's fraud probability in real time."},
        ]
        with fraud_qa.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

        job, logs = run_pipeline(PROMPT_5, [fraud_qa])
        assert job["status"] == "completed", f"job failed: {job.get('error')}\n{''.join(logs[-40:])}"

        # Hardware gate detected insufficient local resources
        dec = job["decision"]
        assert dec["track"] == "llm_cloud_handoff"
        assert dec["is_feasible_local"] is False
        assert any("feasible" in r.lower() or "exceeds" in r.lower() for r in dec["reasons"])

        # Intent captured the model
        assert job["intent"]["model_family"] == "llama-3"
        assert job["intent"]["model_size_b"] == 8.0

        # Dataset curated cleanly
        m = job["metrics"]
        assert m["dataset_rows"] >= 50  # augmented from 4 rows
        assert m["model_repo"].startswith("meta-llama/Llama-3")

        # All handoff artifacts generated
        jdir = JOBS_DIR / job["job_id"]
        for name in ("recipe.yaml", "train_qlora.py", "colab_train.ipynb", "GPU_LAUNCH.md",
                     "cloud_train.jsonl"):
            assert (jdir / name).exists(), f"missing {name}"
            assert (jdir / name).stat().st_size > 0

        # train_qlora.py compiles; notebook is valid; recipe parses
        import py_compile
        py_compile.compile(str(jdir / "train_qlora.py"), doraise=True)
        nb = json.loads((jdir / "colab_train.ipynb").read_text())
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5
        recipe_text = (jdir / "recipe.yaml").read_text()
        assert "bitsandbytes" in recipe_text and "qlora" in recipe_text.lower() or "4-bit" in recipe_text

        # Verification checks recorded
        v = m["verification"]
        assert v["ok"] is True
        assert all("OK" in c for c in v["cloud_bundle_checks"])

        # Export zip exists with the handoff bundle
        assert (jdir / f"automodel-{job['job_id']}.zip").exists()


# ===========================================================================
# Test Case 6 — Docker & Standalone Export Verification
# ===========================================================================


class Test6DockerExport:
    def test_export_standalone_and_docker(self, diabetes_csv):
        job, _ = run_pipeline(PROMPT_1, [diabetes_csv])
        assert job["status"] == "completed"
        jdir = JOBS_DIR / job["job_id"]
        export = jdir / "export"

        # All required bundle files present
        required = ["serve.py", "run_cli.py", "index.html", "recipe.yaml",
                    "eval_report.json", "MODEL_CARD.md", "requirements.txt",
                    "Dockerfile", "docker-compose.yml", "start_docker.sh",
                    "start_docker.bat", "model.pkl", "model_meta.json"]
        for name in required:
            assert (export / name).exists(), f"missing export file: {name}"

        # Dockerfile valid
        from app.package_builder import validate_dockerfile
        assert validate_dockerfile(export / "Dockerfile") == []

        # serve.py boots with ZERO parent-repo PYTHONPATH and serves 200 OK
        proc, status = boot_serve(export, 8937)
        try:
            assert status == 200, "/health must return 200 OK"
            code, body = post_json("http://127.0.0.1:8937/predict", {
                "features": {"glucose": 150, "bmi": 30, "age": 45,
                             "blood_pressure": 78, "insulin": 90}})
            assert code == 200, body
            assert "prediction" in body
        finally:
            stop(proc)

        # Zip bundle is complete and self-contained
        import zipfile
        zip_path = jdir / f"automodel-{job['job_id']}.zip"
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            for name in required:
                assert name in names, f"zip missing {name}"
            # Extract to a temp dir OUTSIDE the repo and boot it there
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                zf.extractall(td)
                extracted = Path(td)
                assert (extracted / "serve.py").exists()
                proc2, status2 = boot_serve(extracted, 8938)
                try:
                    assert status2 == 200, "extracted zip /health must return 200"
                    code2, body2 = post_json("http://127.0.0.1:8938/predict", {
                        "features": {"glucose": 160, "bmi": 32, "age": 50,
                                     "blood_pressure": 80, "insulin": 100}})
                    assert code2 == 200
                    assert "prediction" in body2
                finally:
                    stop(proc2)

        # Verification recorded in metrics
        v = job["metrics"]["verification"]
        assert v["health_ok"] is True
        assert v["inference_ok"] is True
        assert any("Dockerfile syntax: OK" in line for line in v["verification"])
