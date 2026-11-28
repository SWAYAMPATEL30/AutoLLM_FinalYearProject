"""Self-contained FastAPI server — Classical Tabular ML export.

Zero dependency on the parent repo. Endpoints:
  GET  /health     -> {"status": "ok"}
  POST /predict    -> {"features": {...}} -> {"prediction": ..., ...}
  GET  /model_info
"""
import json
import os
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model.pkl"
META_PATH = BASE / "model_meta.json"

with open(META_PATH, "r", encoding="utf-8") as _fh:
    META = json.load(_fh)

TARGET = META["target"]
IS_CLASSIFICATION = META["is_classification"]
CLASSES = META["classes"]
FEATURES = META["features"]
FEATURE_TYPES = META["feature_types"]

app = FastAPI(title=META.get("job_name", "AutoModel Tabular"), version="1.0.0")


class PredictRequest(BaseModel):
    features: dict


_model = None


def _load():
    global _model
    if _model is None:
        with open(MODEL_PATH, "rb") as fh:
            _model = pickle.load(fh)
    return _model


def _normalize(features: dict) -> pd.DataFrame:
    row = {}
    for col in FEATURES:
        if col in features and features[col] is not None:
            row[col] = features[col]
        elif FEATURE_TYPES.get(col) == "numeric":
            row[col] = 0.0
        else:
            row[col] = "unknown"
    return pd.DataFrame([row])[FEATURES]


@app.get("/health")
def health():
    return {"status": "ok", "model": "tabular-ml", "target": TARGET}


@app.get("/model_info")
def model_info():
    report = {}
    if (BASE / "eval_report.json").exists():
        report = json.loads((BASE / "eval_report.json").read_text())
    return {
        "target": TARGET,
        "is_classification": IS_CLASSIFICATION,
        "classes": CLASSES,
        "features": FEATURES,
        "winner": META.get("winner"),
        "metrics": report.get("metrics", {}),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    model = _load()
    df = _normalize(req.features)
    try:
        pred = model.predict(df)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"prediction failed: {exc}")
    out = {"prediction": pred[0].item() if hasattr(pred[0], "item") else pred[0]}
    if IS_CLASSIFICATION:
        proba = model.predict_proba(df)[0]
        label = str(pred[0])
        out["class"] = label
        out["probabilities"] = {c: round(float(p), 4) for c, p in zip(CLASSES, proba)}
    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
