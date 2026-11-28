"""Persistent SQLite job registry — model history survives restarts."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .config import DB_PATH, JOBS_DIR

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _json_safe(obj: Any) -> Any:
    """Recursively replace NaN/inf floats with None so values are JSON-compliant
    (Starlette's JSONResponse uses allow_nan=False; NaN would 500 the API)."""
    import math
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _init_schema() -> None:
    with _lock, _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id        TEXT PRIMARY KEY,
                created_at    REAL NOT NULL,
                updated_at    REAL NOT NULL,
                status        TEXT NOT NULL DEFAULT 'queued',
                stage         TEXT NOT NULL DEFAULT 'intent',
                stage_index   INTEGER NOT NULL DEFAULT 0,
                prompt        TEXT NOT NULL,
                mode_override TEXT,
                files         TEXT,
                intent        TEXT,
                hardware      TEXT,
                profile       TEXT,
                decision      TEXT,
                metrics       TEXT,
                error         TEXT,
                export_dir    TEXT,
                zip_path      TEXT
            )
            """
        )
        conn.commit()


_init_schema()


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


def create_job(job_id: str, prompt: str, mode_override: Optional[str], files: list[str]) -> None:
    now = time.time()
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT INTO jobs (job_id, created_at, updated_at, status, prompt, mode_override, files) "
            "VALUES (?, ?, ?, 'queued', ?, ?, ?)",
            (job_id, now, now, prompt, mode_override, json.dumps(files)),
        )
        conn.commit()
    (JOBS_DIR / job_id).mkdir(parents=True, exist_ok=True)


def update_job(job_id: str, **fields: Any) -> None:
    allowed = {
        "status", "stage", "stage_index", "intent", "hardware",
        "profile", "decision", "metrics", "error", "export_dir", "zip_path",
    }
    cols = {k: v for k, v in fields.items() if k in allowed}
    if not cols:
        return
    # JSON-serialize structured fields (sanitize NaN/inf first)
    for key in ("intent", "hardware", "profile", "decision", "metrics"):
        if key in cols and isinstance(cols[key], (dict, list)):
            cols[key] = json.dumps(_json_safe(cols[key]), default=str)
    cols["updated_at"] = time.time()
    assignments = ", ".join(f"{k} = ?" for k in cols)
    values = list(cols.values()) + [job_id]
    with _lock, _connect() as conn:
        conn.execute(f"UPDATE jobs SET {assignments} WHERE job_id = ?", values)
        conn.commit()


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    with _lock, _connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        return None
    job = dict(row)
    for key in ("files", "intent", "hardware", "profile", "decision", "metrics"):
        if job.get(key):
            try:
                job[key] = _json_safe(json.loads(job[key]))
            except (json.JSONDecodeError, TypeError):
                pass
    return job


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT job_id, created_at, updated_at, status, stage, prompt, mode_override, decision, metrics "
            "FROM jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    jobs = []
    for row in rows:
        job = dict(row)
        if job.get("decision"):
            try:
                job["decision"] = _json_safe(json.loads(job["decision"]))
            except (json.JSONDecodeError, TypeError):
                pass
        if job.get("metrics"):
            try:
                job["metrics"] = _json_safe(json.loads(job["metrics"]))
            except (json.JSONDecodeError, TypeError):
                pass
        jobs.append(job)
    return jobs


def job_dir(job_id: str) -> Path:
    path = JOBS_DIR / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path
