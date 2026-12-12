"""AutoModel Studio — CLI entry point.

Usage:
  python -m app.cli build "Analyze this CSV and build the best model..." [--file data.csv] [--mode auto]
  python -m app.cli list
  python -m app.cli status <job_id>
  python -m app.cli serve <job_id>   # serve an exported model standalone
  python -m app.cli predict <job_id> '{"glucose": 148, "bmi": 33.6}'
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def cmd_build(args) -> int:
    from .core import job_registry
    from .orchestrator import Orchestrator

    job_id = job_registry.new_job_id()
    files = [Path(f) for f in (args.file or [])]
    for f in files:
        if not f.exists():
            print(f"error: file not found: {f}", file=sys.stderr)
            return 2
    job_registry.create_job(job_id, args.prompt, args.mode, [f.name for f in files])

    def log(line: str):
        print(line, flush=True)

    orch = Orchestrator(job_id, args.prompt, args.mode, files, log=log)
    try:
        orch.run()
    except Exception:  # noqa: BLE001
        pass
    job = job_registry.get_job(job_id)
    print(f"\njob_id: {job_id}")
    print(f"status: {job['status']}")
    if job.get("decision"):
        print(f"track:  {job['decision'].get('track')}")
    if job.get("metrics"):
        print("metrics:")
        print(json.dumps(job["metrics"], indent=2, default=str)[:2000])
    return 0 if job["status"] == "completed" else 1


def cmd_list(_args) -> int:
    from .core import job_registry
    jobs = job_registry.list_jobs()
    if not jobs:
        print("no jobs")
        return 0
    for j in jobs:
        dec = j.get("decision") or {}
        print(f"{j['job_id']}  {j['status']:<10} {dec.get('track', '—'):<18} {j['prompt'][:60]}")
    return 0


def cmd_status(args) -> int:
    from .core import job_registry
    job = job_registry.get_job(args.job_id)
    if job is None:
        print("job not found", file=sys.stderr)
        return 1
    print(json.dumps(job, indent=2, default=str))
    return 0


def cmd_serve(args) -> int:
    """Serve an exported model using its self-contained serve.py."""
    from .core.config import JOBS_DIR
    export = JOBS_DIR / args.job_id / "export"
    if not (export / "serve.py").exists():
        print(f"no export for job {args.job_id}", file=sys.stderr)
        return 1
    import subprocess
    return subprocess.call([sys.executable, str(export / "serve.py")], cwd=str(export))


def cmd_predict(args) -> int:
    from . import playground
    features = json.loads(args.features)
    out = playground.predict_tabular(args.job_id, features)
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="automodel", description="AutoModel Studio CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="run a full build pipeline")
    p_build.add_argument("prompt")
    p_build.add_argument("--file", action="append", help="input file (repeatable)")
    p_build.add_argument("--mode", default=None,
                         choices=["auto", "classical_ml", "from_scratch", "qwen_lora",
                                  "rag", "cloud_handoff", "autonomous_codegen"])
    p_build.set_defaults(fn=cmd_build)

    p_list = sub.add_parser("list", help="list jobs")
    p_list.set_defaults(fn=cmd_list)

    p_status = sub.add_parser("status", help="show job detail")
    p_status.add_argument("job_id")
    p_status.set_defaults(fn=cmd_status)

    p_serve = sub.add_parser("serve", help="serve an exported model")
    p_serve.add_argument("job_id")
    p_serve.set_defaults(fn=cmd_serve)

    p_pred = sub.add_parser("predict", help="predict with an exported tabular model")
    p_pred.add_argument("job_id")
    p_pred.add_argument("features", help="JSON features")
    p_pred.set_defaults(fn=cmd_predict)

    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
