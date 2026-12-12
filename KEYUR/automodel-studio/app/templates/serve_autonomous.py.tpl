"""Self-contained FastAPI server — Autonomous Code-Gen export.

Delegates predictions to the generated `infer_custom.py::predict(payload)` module.
Endpoints:
  GET  /health   -> {"status": "ok"}
  POST /predict  -> {"features": {...}} -> infer_custom.predict(...)
  POST /generate -> {"prompt": "..."}   -> infer_custom.predict(...)
"""
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))

app = FastAPI(title=META.get("job_name", "AutoModel Autonomous CodeGen"), version="1.0.0")

_INFER_MOD = None


def _get_infer():
    global _INFER_MOD
    if _INFER_MOD is None:
        spec = importlib.util.spec_from_file_location("infer_custom", str(BASE / "infer_custom.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _INFER_MOD = mod
    return _INFER_MOD


class PredictRequest(BaseModel):
    features: Optional[dict[str, Any]] = None
    prompt: Optional[str] = None


class GenerateRequest(BaseModel):
    prompt: str


@app.get("/health")
def health():
    return {"status": "ok", "track": "autonomous_codegen", "codegen_model": META.get("codegen_model")}


@app.post("/predict")
def predict(req: PredictRequest):
    payload = req.features if req.features is not None else {"prompt": req.prompt or ""}
    return _get_infer().predict(payload)


@app.post("/generate")
def generate(req: GenerateRequest):
    out = _get_infer().predict({"prompt": req.prompt})
    if "response" not in out:
        out["response"] = json.dumps(out, indent=2, default=str)
    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
