"""Pipeline Orchestrator — runs the 6-stage build for a job.

Stages:
  1. intent    — Context Understanding (Qwen 2.5 subprocess + rule fallback)
  2. hardware  — Hardware Feasibility Gate
  3. data      — Dataset Acquisition + Deep Profiling + Cleaning
  4. decision  — Intelligent Decision Engine
  5. train     — Multi-Paradigm Execution (5 tracks)
  6. package   — Evaluation, Packaging & Dockerization
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from .core import job_registry
from .core.analyzer import (DatasetProfile, classify_schema, load_table,
                            profile_dataset, save_splits)
from .core.config import STAGES, JOBS_DIR
from .core.data_sources import acquire_from_hf, generate_synthetic_qa, generate_synthetic_tabular
from .core.decision_engine import Decision, decide
from .core.evaluator import evaluate_slm, evaluate_tabular
from .core.hardware_calc import estimate_hardware
from .core.intent_parser import Intent, parse_intent
from .package_builder import build_export, verify_package

LogFn = Callable[[str], None]


def _stage_index(name: str) -> int:
    return STAGES.index(name)


class Orchestrator:
    def __init__(self, job_id: str, prompt: str, mode_override: Optional[str],
                 uploaded_files: list[Path], log: LogFn):
        self.job_id = job_id
        self.prompt = prompt
        self.mode_override = mode_override
        self.uploaded_files = uploaded_files
        self.log = log
        self.job_dir = job_registry.job_dir(job_id)
        self.intent: Optional[Intent] = None
        self.hardware = None
        self.profile: Optional[DatasetProfile] = None
        self.decision: Optional[Decision] = None
        self.metrics: dict = {}
        self.artifacts: dict = {}
        self.track_result = None

    # ------------------------------------------------------------------ utils
    def _set_stage(self, stage: str) -> None:
        job_registry.update_job(self.job_id, status="running", stage=stage,
                                stage_index=_stage_index(stage))
        self.log(f"\n{'=' * 62}\n[stage { _stage_index(stage) + 1}/6] {stage.upper()}\n{'=' * 62}")

    def _fail(self, stage: str, exc: Exception) -> None:
        self.log(f"[error] stage '{stage}' failed: {exc}")
        self.log(traceback.format_exc(limit=5))
        job_registry.update_job(self.job_id, status="failed", stage=stage,
                                error=f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ stages
    def stage_intent(self) -> None:
        self._set_stage("intent")
        files = [p.name for p in self.uploaded_files]
        self.intent = parse_intent(self.prompt, files, log=self.log)
        job_registry.update_job(self.job_id, intent=self.intent.model_dump())
        self.log(f"[intent] domain={self.intent.domain} task={self.intent.task_type} "
                 f"paradigm_hint={self.intent.paradigm_hint} "
                 f"size_mb={self.intent.target_size_mb} model={self.intent.model_family} "
                 f"({self.intent.model_size_b}B) source={self.intent.source}")

    def stage_hardware(self) -> None:
        self._set_stage("hardware")
        self.hardware = estimate_hardware(log=self.log)
        job_registry.update_job(self.job_id, hardware=self.hardware.to_dict())

    def stage_data(self) -> None:
        self._set_stage("data")
        # 1) Uploaded data?
        if self.uploaded_files:
            primary = self.uploaded_files[0]
            self.log(f"[data] using uploaded file: {primary.name}")
            self.profile = profile_dataset(
                primary,
                source="upload",
                prompt=self.prompt,
                target_hint=self.intent.target_column,
                drop_hints=self.intent.drop_columns,
                log=self.log,
            )
            if (self.profile.target_column
                    and self.profile.columns.get(self.profile.target_column) == "categorical"
                    and self.intent.task_type == "regression"):
                self.intent.task_type = "classification"
                job_registry.update_job(self.job_id, intent=self.intent.model_dump())
                self.log(f"[data] reconciled intent task_type -> classification (target '{self.profile.target_column}' is categorical)")
            self._save_splits()
            job_registry.update_job(self.job_id, profile=self.profile.to_dict())
            return

        # 2) Live Hugging Face search
        if self.intent.search_queries:
            self.log("[data] no upload — searching Hugging Face Hub...")
            acquired = acquire_from_hf(
                self.intent.search_queries, self.intent.language, self.job_dir,
                schema_hint="INSTRUCTION_QA" if self.intent.task_type in
                ("instruction_qa", "chat", "summarization", "code") else "TABULAR_NUMERIC_CATEGORICAL",
                log=self.log)
            if acquired is not None:
                self.profile = profile_dataset(Path(acquired.path), source="huggingface", log=self.log)
                self.profile.notes.extend(acquired.notes)
                self._save_splits()
                job_registry.update_job(self.job_id, profile=self.profile.to_dict())
                return

        # 3) Autonomous synthetic generator
        self.log("[data] no dataset found — autonomous synthetic generator")
        if self.intent.task_type in ("classification", "regression"):
            path = generate_synthetic_tabular(
                self.intent.domain, 400, self.job_dir,
                task="classification" if self.intent.task_type == "classification" else "regression",
                log=self.log)
        else:
            path = generate_synthetic_qa(self.intent.domain, 200, self.job_dir, log=self.log)
        self.profile = profile_dataset(path, source="synthetic", log=self.log)
        self._save_splits()
        job_registry.update_job(self.job_id, profile=self.profile.to_dict())

    def _save_splits(self) -> None:
        if self.profile is None:
            return
        if self.profile.schema in ("TABULAR_NUMERIC_CATEGORICAL", "INSTRUCTION_QA"):
            df = load_table(Path(self.profile.path))
            task_type = self.intent.task_type if self.intent else None
            save_splits(self.profile, df, self.profile.target_column, self.job_dir,
                        log=self.log, task_type=task_type)
            job_registry.update_job(self.job_id, profile=self.profile.to_dict())

    def stage_decision(self) -> None:
        self._set_stage("decision")
        self.decision = decide(self.intent, self.profile, self.hardware,
                               mode_override=self.mode_override, log=self.log)
        job_registry.update_job(self.job_id, decision=self.decision.to_dict())

    def stage_train(self) -> None:
        self._set_stage("train")
        track = self.decision.track
        self.log(f"[train] executing track: {track} "
                 f"({self.decision.sub_mode or ''})".strip())
        if track == "classical_ml":
            from .tracks.ml_tabular import run as run_tabular
            self.track_result = run_tabular(self.job_dir, self.profile, self.intent,
                                            self.hardware, log=self.log)
            self._collect_tabular_artifacts()
        elif track == "from_scratch":
            if self.decision.sub_mode == "pure_code":
                from .tracks.from_scratch import run_pure_code
                self.track_result = run_pure_code(self.job_dir, self.profile, self.intent,
                                                  self.hardware, log=self.log)
                self._collect_purecode_artifacts()
            else:
                from .tracks.from_scratch import run_scratch_slm
                self.track_result = run_scratch_slm(self.job_dir, self.profile, self.intent,
                                                    self.hardware, log=self.log)
                self._collect_scratch_artifacts()
        elif track == "qwen_lora":
            from .tracks.qwen_lora import run as run_lora
            self.track_result = run_lora(self.job_dir, self.profile, self.intent,
                                         self.hardware,
                                         base_model=self.decision.base_model, log=self.log)
            self._collect_lora_artifacts()
        elif track == "rag_pipeline":
            from .tracks.rag_pipeline import run as run_rag
            self.track_result = run_rag(self.job_dir, self.profile, self.intent,
                                        self.hardware, log=self.log)
            self._collect_rag_artifacts()
        elif track == "llm_cloud_handoff":
            from .tracks.llm_cloud_handoff import run as run_cloud
            self.track_result = run_cloud(self.job_dir, self.profile, self.intent,
                                          self.hardware, log=self.log)
            self._collect_cloud_artifacts()
        elif track == "autonomous_codegen":
            from .tracks.autonomous_codegen import run as run_codegen
            self.track_result = run_codegen(
                self.job_dir, self.profile, self.intent,
                self.hardware, prompt=self.prompt, log=self.log,
            )
            self._collect_autonomous_artifacts()
        else:
            raise RuntimeError(f"unknown track: {track}")

    # ------------------------------------------------------------- artifacts
    def _collect_tabular_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.metrics)
        self.metrics["cv_scores"] = r.cv_scores
        self.metrics["winner"] = r.winner_name
        self.artifacts = {
            "files": {"model.pkl": r.model_path},
            "target_column": r.target_column,
            "is_classification": r.is_classification,
            "classes": r.classes,
            "feature_columns": r.feature_columns,
            "feature_types": {c: self.profile.columns.get(c, "numeric")
                              for c in r.feature_columns} if self.profile else {},
            "winner": r.winner_name,
            "feature_importance": r.feature_importance,
            "confusion_matrix": r.confusion_matrix,
            "hardware": self.hardware.to_dict(),
        }
        # Sample features from the test set for the verification payload
        try:
            import pandas as pd
            test = pd.read_csv(self.profile.test_path)
            sample = test.iloc[0].to_dict()
            sample.pop(r.target_column, None)
            self.artifacts["sample_features"] = {
                k: (None if _isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in sample.items()}
        except Exception:  # noqa: BLE001
            pass

    def _collect_lora_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.metrics)
        self.metrics["train_loss"] = r.train_loss
        self.metrics["val_loss"] = r.val_loss
        self.artifacts = {
            "files": {"adapter": r.adapter_path, "tokenizer": r.tokenizer_path},
            "base_model": r.base_model,
            "lora_config": r.lora_config,
            "sample_question": self._first_test_question(),
            "hardware": self.hardware.to_dict(),
        }

    def _collect_scratch_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.metrics)
        self.metrics["train_loss"] = r.train_loss
        self.metrics["val_loss"] = r.val_loss
        self.artifacts = {
            "files": {"model.pt": r.model_path, "tokenizer.json": r.tokenizer_path},
            "config": r.model_config,
            "params_m": r.metrics.get("params_m"),
            "sample_question": self._first_test_question(),
            "hardware": self.hardware.to_dict(),
        }

    def _collect_purecode_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.get("metrics", {}))
        self.metrics["kb_size"] = r.get("kb_size")
        self.metrics["self_test"] = r.get("self_test")
        self.artifacts = {
            "files": {"kb.jsonl": str(self.job_dir / "artifacts" / "kb.jsonl")},
            "sample_question": r.get("self_test", {}).get("query", "What is the capital of France?"),
            "hardware": self.hardware.to_dict(),
        }

    def _collect_rag_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.metrics)
        self.metrics["sample_qa"] = r.sample_qa
        self.artifacts = {
            "files": {"chunks.jsonl": r.chunks_path},
            "model": r.model,
            "sample_question": r.sample_qa[0]["question"] if r.sample_qa else "What does this document cover?",
            "hardware": self.hardware.to_dict(),
        }

    def _collect_autonomous_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.metrics)
        self.metrics["repair_history"] = r.repair_history
        self.artifacts = {
            "files": r.model_files,
            "codegen_model": r.metrics.get("codegen_model"),
            "sample_features": r.sample_payload,
            "target_column": self.profile.target_column if self.profile else None,
            "feature_columns": self.profile.feature_columns if self.profile else [],
            "feature_types": {c: self.profile.columns.get(c, "numeric")
                              for c in (self.profile.feature_columns or [])} if self.profile else {},
            "hardware": self.hardware.to_dict(),
        }

    def _collect_cloud_artifacts(self) -> None:
        r = self.track_result
        self.metrics = dict(r.metrics)
        self.artifacts = {
            "files": {
                "recipe.yaml": r.recipe_path,
                "train_qlora.py": r.train_script_path,
                "colab_train.ipynb": r.notebook_path,
                "GPU_LAUNCH.md": r.launch_doc_path,
                "cloud_train.jsonl": r.dataset_path,
            },
            "hardware": self.hardware.to_dict(),
        }

    def _first_test_question(self) -> str:
        if self.profile and self.profile.test_path and Path(self.profile.test_path).exists():
            try:
                with open(self.profile.test_path, "r", encoding="utf-8") as fh:
                    first = fh.readline().strip()
                if first:
                    rec = json.loads(first)
                    return str(rec.get("instruction") or rec.get("question") or
                               rec.get("prompt") or "Hello")
            except Exception:  # noqa: BLE001
                pass
        return "Hello, who are you?"

    # ---------------------------------------------------------------- package
    def stage_package(self) -> None:
        self._set_stage("package")
        track = self.decision.track

        # ---- Evaluation -----------------------------------------------------
        eval_samples = []
        if track == "qwen_lora":
            comp = evaluate_slm(
                self.job_dir, self.track_result.base_model, self.track_result.adapter_path,
                self.profile.test_path, domain=self.intent.domain, log=self.log)
            self.metrics["baseline_vs_fine_tuned"] = {
                "baseline": comp.baseline, "fine_tuned": comp.fine_tuned,
                "improvement": comp.improvement}
            eval_samples = comp.samples
        elif track == "classical_ml":
            self.metrics = evaluate_tabular(
                self.job_dir, self.track_result.model_path, self.profile.test_path,
                self.track_result.target_column, self.track_result.is_classification,
                self.track_result.classes, log=self.log)
            self.metrics["winner"] = self.track_result.winner_name
            self.metrics["cv_scores"] = self.track_result.cv_scores
            self.metrics["feature_importance"] = self.track_result.feature_importance
        elif track == "rag_pipeline":
            self.metrics["sample_qa"] = self.track_result.sample_qa
            eval_samples = self.track_result.sample_qa
        elif track == "from_scratch" and self.decision.sub_mode == "pure_code":
            eval_samples = [self.track_result.get("self_test", {})]
        elif track == "autonomous_codegen":
            eval_samples = [{"sample_payload": self.track_result.sample_payload, "prediction": self.track_result.sample_prediction}]

        self.artifacts["eval_samples"] = eval_samples
        job_registry.update_job(self.job_id, metrics=self.metrics)

        # ---- Export bundle ------------------------------------------------------
        export = build_export(self.job_dir, self.job_id, self.prompt, track,
                              self.decision.sub_mode, self.decision, self.profile,
                              self.metrics, self.artifacts, log=self.log)
        job_registry.update_job(self.job_id, export_dir=str(export))

        # ---- Cloud handoff: no local serve.py to verify ---------------------------
        if track == "llm_cloud_handoff":
            self._verify_cloud_bundle()
            job_registry.update_job(self.job_id, status="completed",
                                    metrics=self.metrics,
                                    zip_path=str(self.job_dir / f"automodel-{self.job_id}.zip"))
            self.log("\n[done] cloud handoff bundle complete (no local training/serve)")
            return

        # ---- Docker / local verification ---------------------------------------------
        pkg = verify_package(export, self.job_id, track, self.decision.sub_mode,
                             self.artifacts, log=self.log)
        self.metrics["verification"] = pkg.to_dict()
        job_registry.update_job(self.job_id, status="completed",
                                metrics=self.metrics, zip_path=str(self.job_dir / f"automodel-{self.job_id}.zip"))
        for line in pkg.verification:
            self.log(f"[verify] {line}")
        if pkg.errors:
            for e in pkg.errors:
                self.log(f"[verify][error] {e}")
        self.log(f"\n[done] job {self.job_id} completed — export at {export}")

    def _verify_cloud_bundle(self) -> None:
        """Cloud handoff: verify all artifacts exist + recipe parses + script compiles."""
        checks = []
        ok = True
        for name in ("recipe.yaml", "train_qlora.py", "colab_train.ipynb", "GPU_LAUNCH.md",
                     "cloud_train.jsonl"):
            p = self.job_dir / name
            exists = p.exists() and p.stat().st_size > 0
            checks.append(f"{name}: {'OK' if exists else 'MISSING'}")
            ok = ok and exists
        # train_qlora.py must compile
        try:
            import py_compile
            py_compile.compile(str(self.job_dir / "train_qlora.py"), doraise=True)
            checks.append("train_qlora.py compiles: OK")
        except Exception as exc:  # noqa: BLE001
            checks.append(f"train_qlora.py compiles: FAILED ({exc})")
            ok = False
        # notebook must be valid JSON
        try:
            nb = json.loads((self.job_dir / "colab_train.ipynb").read_text())
            assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 3
            checks.append("colab_train.ipynb valid: OK")
        except Exception as exc:  # noqa: BLE001
            checks.append(f"colab_train.ipynb valid: FAILED ({exc})")
            ok = False
        self.metrics["verification"] = {"cloud_bundle_checks": checks, "ok": ok}
        for c in checks:
            self.log(f"[verify] {c}")

    # -------------------------------------------------------------------- run
    def run(self) -> None:
        t0 = time.time()
        try:
            self.stage_intent()
            self.stage_hardware()
            self.stage_data()
            self.stage_decision()
            self.stage_train()
            self.stage_package()
            self.log(f"\n[summary] total pipeline time: {time.time() - t0:.1f}s")
        except Exception as exc:  # noqa: BLE001
            self._fail("unknown", exc)
            raise


def _isna(v) -> bool:
    try:
        import math
        if v is None:
            return True
        if isinstance(v, float) and math.isnan(v):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False
