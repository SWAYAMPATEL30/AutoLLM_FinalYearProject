"""AutoModel Studio — FastAPI application.

Multi-modal input layer: Web UI + CLI + REST API.
  - POST /api/jobs            — create a build job (prompt + optional files + mode)
  - GET  /api/jobs            — list jobs (persistent SQLite registry)
  - GET  /api/jobs/{id}       — job detail (intent, profile, decision, metrics)
  - GET  /api/status/{id}     — polling status (stage, progress, logs tail)
  - WS   /ws/{id}             — WebSocket streaming logs + stage + loss curve
  - GET  /api/jobs/{id}/logs  — full log stream
  - GET  /api/jobs/{id}/download — .zip standalone bundle
  - GET  /api/jobs/{id}/recipe    — recipe.yaml
  - GET  /api/jobs/{id}/eval      — eval_report.json
  - GET  /                    — Web Studio (index.html)
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import (FastAPI, File, Form, HTTPException, UploadFile, WebSocket,
                     WebSocketDisconnect)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .core import job_registry
from .core.config import JOBS_DIR, STAGES
from .orchestrator import Orchestrator

app = FastAPI(title="AutoModel Studio", version=__version__)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

WEB_DIR = Path(__file__).resolve().parent / "web"

# ---------------------------------------------------------------------------
# In-memory log buffers + WebSocket fan-out (per job)
# ---------------------------------------------------------------------------


class JobStream:
    def __init__(self):
        self.logs: list[str] = []
        self.loss_curve: list[dict] = []
        self.subscribers: set[asyncio.Queue] = set()
        self.lock = threading.Lock()

    def emit(self, line: str) -> None:
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 5000:
                self.logs = self.logs[-5000:]
        # Detect loss updates for the live curve
        for key in ("train_loss=", "val_loss="):
            if key in line:
                try:
                    epoch_part, loss_part = line.split(key)[1].split()
                    loss_val = float(loss_part.split()[0])
                    epoch = int(line.split("epoch")[1].split(":")[0].strip())
                    kind = "train" if key == "train_loss=" else "val"
                    self.loss_curve.append({"epoch": epoch, "kind": kind, "loss": loss_val})
                except (ValueError, IndexError):
                    pass
        for q in list(self.subscribers):
            try:
                q.put_nowait({"type": "log", "data": line})
            except asyncio.QueueFull:
                pass

    def emit_stage(self, stage: str, index: int) -> None:
        for q in list(self.subscribers):
            try:
                q.put_nowait({"type": "stage", "data": {"stage": stage, "index": index}})
            except asyncio.QueueFull:
                pass

    def emit_loss(self, point: dict) -> None:
        self.loss_curve.append(point)
        for q in list(self.subscribers):
            try:
                q.put_nowait({"type": "loss", "data": point})
            except asyncio.QueueFull:
                pass


STREAMS: dict[str, JobStream] = {}
RUNNING: dict[str, threading.Thread] = {}


def _run_job(job_id: str, prompt: str, mode_override: Optional[str],
             files: list[Path]) -> None:
    """Run the orchestrator in a worker thread."""
    stream = STREAMS[job_id]

    def log(line: str):
        stream.emit(line)

    try:
        orch = Orchestrator(job_id, prompt, mode_override, files, log=log)
        # Wrap stage transitions for WebSocket stage events
        orig_set_stage = orch._set_stage

        def set_stage(stage: str):
            orig_set_stage(stage)
            stream.emit_stage(stage, STAGES.index(stage))

        orch._set_stage = set_stage
        orch.run()
    except Exception as exc:  # noqa: BLE001
        stream.emit(f"[fatal] {type(exc).__name__}: {exc}")
    finally:
        RUNNING.pop(job_id, None)
        stream.emit("[stream] job finished")


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/api/health")
def api_health():
    return {"status": "ok", "service": "automodel-studio", "version": __version__}


@app.get("/api/stages")
def api_stages():
    return {"stages": STAGES}


@app.post("/api/jobs", status_code=201)
def create_job(prompt: str = Form(...),
               mode: Optional[str] = Form(default=None),
               files: list[UploadFile] = File(default=None)):
    job_id = job_registry.new_job_id()
    job_registry.create_job(job_id, prompt, mode,
                            [f.filename for f in (files or [])])
    STREAMS[job_id] = JobStream()

    # Save uploaded files
    upload_dir = JOBS_DIR / job_id / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for f in files or []:
        if f.filename:
            dest = upload_dir / Path(f.filename).name
            with dest.open("wb") as out:
                shutil_copyfileobj(f.file, out)
            saved.append(dest)

    thread = threading.Thread(
        target=_run_job, args=(job_id, prompt, mode, saved), daemon=True)
    RUNNING[job_id] = thread
    thread.start()
    return {"job_id": job_id, "status": "queued",
            "status_url": f"/api/status/{job_id}", "ws_url": f"/ws/{job_id}"}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": job_registry.list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    stream = STREAMS.get(job_id)
    logs_tail = stream.logs[-200:] if stream else []
    loss_curve = stream.loss_curve if stream else []
    return {
        "job_id": job_id,
        "status": job["status"],
        "stage": job["stage"],
        "stage_index": job["stage_index"],
        "stages": STAGES,
        "logs": logs_tail,
        "loss_curve": loss_curve,
        "error": job.get("error"),
        "metrics": job.get("metrics"),
        "decision": job.get("decision"),
        "profile": job.get("profile"),
        "intent": job.get("intent"),
    }


@app.get("/api/jobs/{job_id}/logs")
def get_logs(job_id: str):
    stream = STREAMS.get(job_id)
    if stream is None:
        raise HTTPException(404, "no log stream for job")
    return {"logs": stream.logs, "loss_curve": stream.loss_curve}


@app.websocket("/ws/{job_id}")
async def ws_job(websocket: WebSocket, job_id: str):
    if job_registry.get_job(job_id) is None:
        await websocket.close(code=4004)
        return
    await websocket.accept()
    stream = STREAMS.get(job_id)
    if stream is None:
        await websocket.close(code=4004)
        return
    q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    stream.subscribers.add(q)
    try:
        # Send backlog first
        await websocket.send_json({"type": "init", "data": {
            "logs": stream.logs[-500:], "loss_curve": stream.loss_curve,
            "stage": job_registry.get_job(job_id)["stage"]}})
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=15)
                await websocket.send_json(msg)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping", "data": time.time()})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        stream.subscribers.discard(q)


@app.get("/api/jobs/{job_id}/download")
def download_zip(job_id: str):
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    zip_path = JOBS_DIR / job_id / f"automodel-{job_id}.zip"
    if not zip_path.exists():
        raise HTTPException(404, "zip not ready yet")
    return FileResponse(zip_path, filename=zip_path.name, media_type="application/zip")


@app.get("/api/jobs/{job_id}/recipe")
def download_recipe(job_id: str):
    p = JOBS_DIR / job_id / "export" / "recipe.yaml"
    if not p.exists():
        raise HTTPException(404, "recipe not ready yet")
    return FileResponse(p, filename="recipe.yaml", media_type="text/yaml")


@app.get("/api/jobs/{job_id}/eval")
def download_eval(job_id: str):
    p = JOBS_DIR / job_id / "export" / "eval_report.json"
    if not p.exists():
        raise HTTPException(404, "eval report not ready yet")
    return FileResponse(p, filename="eval_report.json", media_type="application/json")


@app.get("/api/jobs/{job_id}/export/{filename}")
def download_export_file(job_id: str, filename: str):
    p = (JOBS_DIR / job_id / "export" / filename).resolve()
    if JOBS_DIR not in p.parents or not p.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(p, filename=filename)


# ---------------------------------------------------------------------------
# Playground proxy (in-process model serving for the Web UI)
# ---------------------------------------------------------------------------


class ProxyGenerate(BaseModel):
    prompt: str


class ProxyPredict(BaseModel):
    features: dict


@app.post("/api/jobs/{job_id}/proxy/generate")
def proxy_generate(job_id: str, req: ProxyGenerate):
    from . import playground
    if job_registry.get_job(job_id) is None:
        raise HTTPException(404, "job not found")
    try:
        return playground.dispatch_generate(job_id, req.prompt)
    except FileNotFoundError:
        raise HTTPException(404, "model not exported yet")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"generation failed: {type(exc).__name__}: {exc}")


@app.post("/api/jobs/{job_id}/proxy/predict")
def proxy_predict(job_id: str, req: ProxyPredict):
    from . import playground
    if job_registry.get_job(job_id) is None:
        raise HTTPException(404, "job not found")
    try:
        return playground.predict_tabular(job_id, req.features)
    except FileNotFoundError:
        raise HTTPException(404, "model not exported yet")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"prediction failed: {type(exc).__name__}: {exc}")


@app.post("/api/jobs/{job_id}/proxy/compare")
def proxy_compare(job_id: str, req: ProxyGenerate):
    from . import playground
    if job_registry.get_job(job_id) is None:
        raise HTTPException(404, "job not found")
    try:
        return playground.dispatch_compare(job_id, req.prompt)
    except FileNotFoundError:
        raise HTTPException(404, "model not exported yet")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"compare failed: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Web Studio
# ---------------------------------------------------------------------------


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/studio")
def studio():
    return FileResponse(WEB_DIR / "index.html")


def shutil_copyfileobj(src, dst) -> None:
    import shutil
    shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
