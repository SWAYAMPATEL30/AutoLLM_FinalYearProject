"""100% Portable Export + Automatic Docker Image.

Every build generates jobs/<job_id>/export/ containing:
  - Trained weights (adapter/ or model.pt or model.pkl) + tokenizer/preprocessor
  - Self-contained serve.py (FastAPI /health, /generate or /predict)
  - run_cli.py, index.html, recipe.yaml, eval_report.json, MODEL_CARD.md
  - minimal requirements.txt (zero dependency on parent repo PYTHONPATH)
  - Dockerfile + docker-compose.yml + start_docker.sh / start_docker.bat

Docker verification:
  - If Docker daemon is running: docker build -t automodel-<job_id> . and
    verify container /health responds 200 OK
  - If Docker is not running: validate Dockerfile syntax + verify serve.py
    boots locally and responds 200 OK on /health and /generate or /predict
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

TEMPLATES = Path(__file__).resolve().parent / "templates"


@dataclass
class PackageResult:
    export_dir: str = ""
    zip_path: str = ""
    docker_available: bool = False
    docker_built: bool = False
    docker_image: str = ""
    health_ok: bool = False
    inference_ok: bool = False
    inference_sample: dict = field(default_factory=dict)
    verification: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "export_dir": self.export_dir,
            "zip_path": self.zip_path,
            "docker_available": self.docker_available,
            "docker_built": self.docker_built,
            "docker_image": self.docker_image,
            "health_ok": self.health_ok,
            "inference_ok": self.inference_ok,
            "inference_sample": self.inference_sample,
            "verification": self.verification,
            "errors": self.errors,
        }


# ---------------------------------------------------------------------------
# Docker availability
# ---------------------------------------------------------------------------


def docker_available() -> bool:
    try:
        proc = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                              capture_output=True, timeout=15)
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def validate_dockerfile(dockerfile: Path) -> list[str]:
    """Lightweight Dockerfile syntax validation (no daemon needed)."""
    problems = []
    text = dockerfile.read_text(encoding="utf-8")
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
    if not lines:
        problems.append("Dockerfile is empty")
        return problems
    if not lines[0].upper().startswith("FROM"):
        problems.append("Dockerfile must start with FROM")
    has_cmd = any(l.upper().startswith(("CMD", "ENTRYPOINT")) for l in lines)
    if not has_cmd:
        problems.append("Dockerfile has no CMD/ENTRYPOINT")
    for i, l in enumerate(lines, 1):
        first = l.split()[0].upper()
        if first not in {"FROM", "RUN", "COPY", "ADD", "WORKDIR", "EXPOSE", "ENV",
                         "ARG", "CMD", "ENTRYPOINT", "HEALTHCHECK", "LABEL", "USER",
                         "VOLUME", "SHELL", "STOPSIGNAL", "ONBUILD"}:
            problems.append(f"line {i}: unknown instruction '{first}'")
    return problems


# ---------------------------------------------------------------------------
# Export bundle
# ---------------------------------------------------------------------------


def _copy_tree(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_run_cli(export: Path, track: str) -> None:
    loader = "_load"  # default for LLM tracks; rag_pipeline overrides to _load_llm
    if track == "classical_ml":
        code = '''"""CLI runner for the exported tabular ML model."""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model_meta.json").read_text())


def main():
    with open(BASE / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    if len(sys.argv) > 1:
        features = json.loads(sys.argv[1])
    else:
        features = json.loads(input("features JSON: "))
    row = {}
    for col in META["features"]:
        if col in features and features[col] is not None:
            row[col] = features[col]
        elif META["feature_types"].get(col) == "numeric":
            row[col] = 0.0
        else:
            row[col] = "unknown"
    df = pd.DataFrame([row])[META["features"]]
    pred = model.predict(df)
    out = {"prediction": pred[0].item() if hasattr(pred[0], "item") else pred[0]}
    if META["is_classification"]:
        proba = model.predict_proba(df)[0]
        out["class"] = str(pred[0])
        out["probabilities"] = {c: round(float(p), 4) for c, p in zip(META["classes"], proba)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
'''
    elif track == "autonomous_codegen":
        code = '''"""CLI runner for the exported Autonomous Code-Gen model."""
import importlib.util
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    raw = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "{}"
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            payload = {"prompt": str(payload)}
    except Exception:
        payload = {"prompt": raw}
    spec = importlib.util.spec_from_file_location("infer_custom", str(BASE / "infer_custom.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(json.dumps(mod.predict(payload), indent=2, default=str))


if __name__ == "__main__":
    main()
'''
    else:
        # rag_pipeline's serve.py exposes _load_llm(); the other LLM tracks use _load().
        loader = "_load_llm" if track == "rag_pipeline" else "_load"
        code = '''"""CLI runner for the exported model (chat/generate)."""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from serve import __LOADER__  # noqa: E402


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else input("prompt: ")
    model, tokenizer = __LOADER__()
    import torch
    messages = [
        {"role": "system", "content": "You are a helpful, precise assistant."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id,
                             eos_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
'''
        code = code.replace("__LOADER__", loader)
    (export / "run_cli.py").write_text(code, encoding="utf-8")


def _write_index_html(export: Path, track: str) -> None:
    endpoint = "/predict" if track in ("classical_ml", "autonomous_codegen") else "/generate"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoModel Studio — Model Playground</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0d1117; color: #e6edf3; min-height: 100vh; padding: 24px; }}
.container {{ max-width: 860px; margin: 0 auto; }}
h1 {{ font-size: 1.4rem; margin-bottom: 4px; }}
.sub {{ color: #8b949e; font-size: .9rem; margin-bottom: 20px; }}
.card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 18px; margin-bottom: 16px; }}
label {{ display: block; font-size: .85rem; color: #8b949e; margin-bottom: 6px; }}
textarea, input {{ width: 100%; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 10px; font-size: .95rem; font-family: inherit; }}
textarea {{ min-height: 90px; resize: vertical; }}
button {{ margin-top: 12px; background: #238636; color: #fff; border: 0; border-radius: 8px; padding: 10px 22px; font-size: .95rem; cursor: pointer; }}
button:hover {{ background: #2ea043; }}
button:disabled {{ background: #21262d; color: #8b949e; cursor: wait; }}
pre {{ background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 14px; white-space: pre-wrap; word-break: break-word; font-size: .9rem; margin-top: 12px; min-height: 40px; }}
.badge {{ display: inline-block; background: #1f6feb33; color: #58a6ff; border-radius: 20px; padding: 2px 10px; font-size: .75rem; margin-left: 8px; }}
</style>
</head>
<body>
<div class="container">
  <h1>AutoModel Studio — Model Playground <span class="badge">standalone export</span></h1>
  <div class="sub">Self-contained model server. No dependency on the parent repository.</div>
  <div class="card">
    <label for="prompt">Prompt / input</label>
    <textarea id="prompt" placeholder="Type a question or JSON features..."></textarea>
    <button id="go" onclick="run()">Run</button>
  </div>
  <div class="card">
    <label>Response</label>
    <pre id="out">—</pre>
  </div>
</div>
<script>
async function run() {{
  const btn = document.getElementById('go');
  const out = document.getElementById('out');
  const prompt = document.getElementById('prompt').value;
  btn.disabled = true; out.textContent = 'Running...';
  try {{
    let body, url = '{endpoint}';
    try {{ body = JSON.parse(prompt); }} catch (e) {{
      body = {{"prompt": prompt}};
    }}
    const r = await fetch(url, {{method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(body)}});
    const data = await r.json();
    out.textContent = JSON.stringify(data, null, 2);
  }} catch (e) {{ out.textContent = 'Error: ' + e; }}
  btn.disabled = false;
}}
</script>
</body>
</html>
"""
    (export / "index.html").write_text(html, encoding="utf-8")


def _write_requirements(export: Path, track: str) -> None:
    if track == "classical_ml":
        reqs = "fastapi>=0.110\nuvicorn[standard]>=0.27\npandas>=2.0\nscikit-learn>=1.3\nnumpy>=1.24\npydantic>=2.0\n"
    elif track == "qwen_lora":
        reqs = ("fastapi>=0.110\nuvicorn[standard]>=0.27\npydantic>=2.0\n"
                "torch>=2.2\ntransformers>=4.41\npeft>=0.11\nsafetensors>=0.4\n")
    elif track == "from_scratch":
        reqs = "fastapi>=0.110\nuvicorn[standard]>=0.27\npydantic>=2.0\ntorch>=2.2\ntokenizers>=0.19\n"
    elif track == "rag_pipeline":
        reqs = ("fastapi>=0.110\nuvicorn[standard]>=0.27\npydantic>=2.0\n"
                "torch>=2.2\ntransformers>=4.41\n")
    elif track == "autonomous_codegen":
        reqs = ("fastapi>=0.110\nuvicorn[standard]>=0.27\npandas>=2.0\n"
                "scikit-learn>=1.3\nnumpy>=1.24\nscipy>=1.11\ntorch>=2.2\npydantic>=2.0\n")
    else:  # pure code
        reqs = "fastapi>=0.110\nuvicorn[standard]>=0.27\npydantic>=2.0\n"
    (export / "requirements.txt").write_text(reqs, encoding="utf-8")


def _write_model_card(export: Path, job_id: str, prompt: str, decision, profile,
                      metrics: dict, track: str) -> None:
    profile_line = ""
    if profile is not None:
        profile_line = (f"- **Schema:** {profile.schema}\n"
                        f"- **Rows:** {profile.row_count}\n"
                        f"- **Quality Score:** {profile.quality_score}/100\n")
    card = f"""# MODEL CARD — AutoModel Studio Job `{job_id}`

## Overview
- **Prompt:** {prompt}
- **Track:** {track}
- **Model:** {decision.model_name if decision else 'n/a'}
- **Base model:** {decision.base_model if decision and decision.base_model else 'n/a'}

## Dataset
{profile_line}
## Decision Rationale
{chr(10).join('- ' + r for r in (decision.reasons if decision else []))}

## Evaluation Metrics
```json
{json.dumps(metrics, indent=2)}
```

## Usage
- **API:** `python serve.py` then `POST /generate` (or `/predict`) with JSON
- **CLI:** `python run_cli.py "your prompt"`
- **Web:** open `index.html` (served at `/` by the API)
- **Docker:** `./start_docker.sh` (or `start_docker.bat`)

## Limitations
- Generated automatically by AutoModel Studio; validate on your own held-out data
  before production use.
"""
    (export / "MODEL_CARD.md").write_text(card, encoding="utf-8")


def build_export(job_dir: Path, job_id: str, prompt: str, track: str, sub_mode: Optional[str],
                 decision, profile, metrics: dict, artifacts: dict, log=print) -> Path:
    """Assemble jobs/<job_id>/export/ — the 100% portable bundle."""
    job_dir = Path(job_dir)
    export = job_dir / "export"
    if export.exists():
        shutil.rmtree(export)
    export.mkdir(parents=True)

    # ---- Cloud handoff: no servable model — bundle the training artifacts ------
    if track == "llm_cloud_handoff":
        for name in ("recipe.yaml", "train_qlora.py", "colab_train.ipynb",
                     "GPU_LAUNCH.md", "cloud_train.jsonl"):
            src = job_dir / name
            if src.exists():
                shutil.copy2(src, export / name)
        meta = {"job_id": job_id, "job_name": f"automodel-{job_id}", "track": track,
                "sub_mode": sub_mode, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "note": "Cloud-GPU handoff bundle — train on a GPU machine, see GPU_LAUNCH.md"}
        (export / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (export / "recipe.yaml").write_text(_to_yaml({
            "job_id": job_id, "prompt": prompt, "track": track,
            "model": decision.model_name if decision else None,
            "base_model": decision.base_model if decision and decision.base_model else None,
            "decision_reasons": decision.reasons if decision else [],
            "metrics": metrics, "hardware": artifacts.get("hardware", {}),
        }), encoding="utf-8")
        (export / "eval_report.json").write_text(json.dumps(
            {"job_id": job_id, "track": track, "metrics": metrics,
             "samples": []}, indent=2), encoding="utf-8")
        _write_model_card(export, job_id, prompt, decision, profile, metrics, track)
        zip_path = job_dir / f"automodel-{job_id}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in export.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(export))
        log(f"[package] cloud handoff bundle: {zip_path} "
            f"({zip_path.stat().st_size / 1e6:.1f} MB)")
        return export

    # ---- serve.py from the right template ------------------------------------
    tpl_map = {
        "classical_ml": "serve_tabular.py.tpl",
        "qwen_lora": "serve_slm.py.tpl",
        "rag_pipeline": "serve_rag.py.tpl",
        "autonomous_codegen": "serve_autonomous.py.tpl",
    }
    if track == "from_scratch":
        tpl = "serve_purecode.py.tpl" if sub_mode == "pure_code" else "serve_scratch.py.tpl"
    else:
        tpl = tpl_map[track]
    (export / "serve.py").write_text((TEMPLATES / tpl).read_text(encoding="utf-8"), encoding="utf-8")

    # ---- model_meta.json (serves config to serve.py) ---------------------------
    meta = {"job_id": job_id, "job_name": f"automodel-{job_id}", "track": track,
            "sub_mode": sub_mode, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if track == "classical_ml":
        meta.update({
            "target": artifacts.get("target_column"),
            "is_classification": artifacts.get("is_classification", True),
            "classes": artifacts.get("classes", []),
            "features": artifacts.get("feature_columns", []),
            "feature_types": artifacts.get("feature_types", {}),
            "winner": artifacts.get("winner"),
        })
    elif track == "qwen_lora":
        meta.update({"base_model": artifacts.get("base_model"), "lora": artifacts.get("lora_config")})
    elif track == "rag_pipeline":
        meta.update({"model": artifacts.get("model")})
    elif track == "from_scratch" and sub_mode != "pure_code":
        meta.update({"config": artifacts.get("config"), "params_m": artifacts.get("params_m")})
    elif track == "autonomous_codegen":
        meta.update({
            "codegen_model": artifacts.get("codegen_model"),
            "target": artifacts.get("target_column"),
            "features": artifacts.get("feature_columns", []),
            "feature_types": artifacts.get("feature_types", {}),
        })
    (export / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ---- weights + tokenizer/preprocessor ---------------------------------------
    for key, src in artifacts.get("files", {}).items():
        if src and Path(src).exists():
            _copy_tree(Path(src), export / key)
    log(f"[package] export assembled at {export}")

    # ---- recipe.yaml ---------------------------------------------------------------
    recipe = {
        "job_id": job_id,
        "prompt": prompt,
        "track": track,
        "sub_mode": sub_mode,
        "model": decision.model_name if decision else None,
        "base_model": decision.base_model if decision and decision.base_model else None,
        "dataset": profile.to_dict() if profile is not None else None,
        "decision_reasons": decision.reasons if decision else [],
        "metrics": metrics,
        "hardware": artifacts.get("hardware", {}),
    }
    (export / "recipe.yaml").write_text(_to_yaml(recipe), encoding="utf-8")

    # ---- eval_report.json -------------------------------------------------------------
    (export / "eval_report.json").write_text(json.dumps(
        {"job_id": job_id, "track": track, "metrics": metrics,
         "samples": artifacts.get("eval_samples", [])}, indent=2), encoding="utf-8")

    # ---- run_cli.py + index.html + requirements.txt + MODEL_CARD.md ---------------------
    _write_run_cli(export, track if track != "from_scratch" else f"from_scratch:{sub_mode}")
    _write_index_html(export, track)
    _write_requirements(export, track if track != "from_scratch" else f"from_scratch:{sub_mode}")
    _write_model_card(export, job_id, prompt, decision, profile, metrics, track)

    # ---- Docker files ---------------------------------------------------------------------
    (export / "Dockerfile").write_text(
        (TEMPLATES / "Dockerfile.tpl").read_text(encoding="utf-8").replace("__JOB_ID__", job_id),
        encoding="utf-8")
    (export / "docker-compose.yml").write_text(
        (TEMPLATES / "docker-compose.yml.tpl").read_text(encoding="utf-8").replace("__JOB_ID__", job_id),
        encoding="utf-8")
    (export / "start_docker.sh").write_text(
        f"""#!/bin/sh
# AutoModel Studio — start the {job_id} model server with Docker
set -e
cd "$(dirname "$0")"
docker build -t automodel-{job_id} .
docker rm -f automodel-{job_id} 2>/dev/null || true
docker run -d --name automodel-{job_id} -p 8000:8000 automodel-{job_id}
echo "Container started. Health: curl http://localhost:8000/health"
""", encoding="utf-8")
    (export / "start_docker.bat").write_text(
        f"""@echo off
rem AutoModel Studio - start the {job_id} model server with Docker
cd /d %~dp0
docker build -t automodel-{job_id} .
docker rm -f automodel-{job_id} 2>nul
docker run -d --name automodel-{job_id} -p 8000:8000 automodel-{job_id}
echo Container started. Health: curl http://localhost:8000/health
""", encoding="utf-8")

    # ---- zip bundle ---------------------------------------------------------------------------
    zip_path = job_dir / f"automodel-{job_id}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in export.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(export))
    log(f"[package] zip bundle: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return export


def _to_yaml(obj, indent: int = 0) -> str:
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}:")
                lines.append(_to_yaml(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}-")
                lines.append(_to_yaml(item, indent + 1))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    return "\n".join(lines)


def _yaml_scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v)
    if any(c in s for c in ":#{}[]&*!|>'\"%@`") or s != s.strip():
        return json.dumps(s)
    return s


# ---------------------------------------------------------------------------
# Verification: Docker build OR local serve.py boot
# ---------------------------------------------------------------------------


def _http_get(url: str, timeout: float = 5.0) -> Optional[int]:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status
    except Exception:  # noqa: BLE001
        return None


def _http_post_json(url: str, payload: dict, timeout: float = 120.0) -> tuple[Optional[int], dict]:
    import urllib.request
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, {"error": str(exc)}


def _inference_payload(track: str, sub_mode: Optional[str], artifacts: dict) -> tuple[str, dict]:
    """Return (endpoint, payload) for the track's inference endpoint."""
    if track == "classical_ml":
        features = {}
        for col in artifacts.get("feature_columns", []):
            if artifacts.get("feature_types", {}).get(col) == "numeric":
                features[col] = 0.0
            else:
                features[col] = "unknown"
        # Use a sample from the test set if available
        sample = artifacts.get("sample_features")
        if sample:
            features.update(sample)
        return "/predict", {"features": features}
    if track == "autonomous_codegen":
        return "/predict", {"features": artifacts.get("sample_features") or {"prompt": "test"}}
    if track == "rag_pipeline":
        return "/generate", {"prompt": artifacts.get("sample_question", "What does this document cover?")}
    if track == "from_scratch" and sub_mode == "pure_code":
        return "/generate", {"prompt": artifacts.get("sample_question", "What is the capital of France?")}
    return "/generate", {"prompt": artifacts.get("sample_question", "Hello, who are you?")}


def verify_package(export: Path, job_id: str, track: str, sub_mode: Optional[str],
                   artifacts: dict, log=print) -> PackageResult:
    """Docker build + health check, or local serve.py boot verification."""
    from .core.config import docker_build_enabled

    result = PackageResult(export_dir=str(export))
    endpoint, payload = _inference_payload(track, sub_mode, artifacts)

    # ---- Dockerfile syntax validation (always) ---------------------------------
    problems = validate_dockerfile(export / "Dockerfile")
    if problems:
        result.errors.extend(problems)
        result.verification.append(f"Dockerfile syntax: FAILED ({problems})")
    else:
        result.verification.append("Dockerfile syntax: OK")

    # ---- Docker daemon path ---------------------------------------------------------
    if docker_build_enabled() and docker_available():
        result.docker_available = True
        image = f"automodel-{job_id}"
        log(f"[verify] Docker daemon available — building {image}...")
        proc = subprocess.run(
            ["docker", "build", "-t", image, str(export)],
            capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            result.errors.append(f"docker build failed: {proc.stderr[-2000:]}")
            result.verification.append("docker build: FAILED")
            return result
        result.docker_built = True
        result.docker_image = image
        result.verification.append(f"docker build: OK ({image})")

        # Run container and check /health
        subprocess.run(["docker", "rm", "-f", f"am-{job_id}"], capture_output=True)
        subprocess.run(
            ["docker", "run", "-d", "--name", f"am-{job_id}", "-p", "8901:8000", image],
            capture_output=True)
        log("[verify] waiting for container /health...")
        status = None
        for _ in range(60):
            status = _http_get("http://127.0.0.1:8901/health", timeout=4)
            if status == 200:
                break
            time.sleep(3)
        result.health_ok = status == 200
        result.verification.append(f"container /health: {'200 OK' if result.health_ok else f'FAILED ({status})'}")
        if result.health_ok:
            code, body = _http_post_json("http://127.0.0.1:8901" + endpoint, payload, timeout=300)
            result.inference_ok = code == 200
            result.inference_sample = body
            result.verification.append(f"container {endpoint}: {'200 OK' if result.inference_ok else f'FAILED ({code})'}")
        subprocess.run(["docker", "rm", "-f", f"am-{job_id}"], capture_output=True)
        return result

    # ---- Local fallback: boot serve.py and check endpoints -----------------------------
    result.docker_available = False
    result.verification.append("Docker daemon: NOT available — using local serve.py boot verification")
    log("[verify] Docker unavailable — booting serve.py locally...")

    port = 8912
    env = dict(os.environ)
    env["PYTHONPATH"] = ""  # ensure zero parent-repo dependency
    env["PORT"] = str(port)
    proc = subprocess.Popen(
        [sys.executable, str(export / "serve.py")],
        cwd=str(export), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for /health
        status = None
        for _ in range(90):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                result.errors.append(f"serve.py exited early: {out[-2000:]}")
                result.verification.append("serve.py boot: FAILED (early exit)")
                return result
            status = _http_get(f"http://127.0.0.1:{port}/health", timeout=3)
            if status == 200:
                break
            time.sleep(2)
        result.health_ok = status == 200
        result.verification.append(f"local /health: {'200 OK' if result.health_ok else f'FAILED ({status})'}")
        if result.health_ok:
            code, body = _http_post_json(f"http://127.0.0.1:{port}{endpoint}", payload, timeout=600)
            result.inference_ok = code == 200
            result.inference_sample = body
            result.verification.append(f"local {endpoint}: {'200 OK' if result.inference_ok else f'FAILED ({code})'}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    return result
