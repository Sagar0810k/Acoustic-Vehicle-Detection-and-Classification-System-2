"""
AVDCS backend API (FastAPI).

Endpoints:
  GET  /health         - liveness check
  GET  /model/info      - config, architecture summary, headline metrics
  GET  /model/metrics    - full evaluation_results.json (per-class precision/recall/F1)
  GET  /model/history     - training_log.csv as JSON records
  GET  /classes          - list of supported vehicle classes
  POST /predict          - upload an audio file, get a classification

Run directly with:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000
or via the project's run.py, which starts this alongside the frontend.
"""

from __future__ import annotations

import csv
import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import inference
from .model_loader import get_config, get_evaluation_results, get_model, get_training_log_path

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

app = FastAPI(
    title="AVDCS API",
    description="Acoustic Vehicle Detection and Classification System",
    version="1.0.0",
)

# Frontend runs on a different port (Streamlit), so allow it to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def load_model_on_startup():
    # Loading TensorFlow + the model can take 30-60s on CPU. Do it once
    # here at server boot rather than on the user's first /predict call,
    # which would otherwise blow past the frontend's request timeout.
    print("Loading model...")
    get_model()
    print("Model loaded and ready.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/classes")
def classes():
    config = get_config()
    return {
        "classes": list(config["idx_to_display"].values()),
        "num_classes": config["num_classes"],
    }


@app.get("/model/info")
def model_info():
    config = get_config()
    return {
        "input_shape": config["input_shape"],
        "sample_rate": config["sample_rate"],
        "clip_duration": config["clip_duration"],
        "n_mels": config["n_mels"],
        "num_classes": config["num_classes"],
        "classes": list(config["idx_to_display"].values()),
        "test_accuracy": config.get("test_accuracy"),
        "export_date": config.get("export_date"),
    }


@app.get("/model/metrics")
def model_metrics():
    results = get_evaluation_results()
    if results is None:
        raise HTTPException(status_code=404, detail="evaluation_results.json not found")
    return results


@app.get("/model/history")
def model_history():
    path = get_training_log_path()
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="training_log.csv not found")

    with open(path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Cast numeric fields for convenience on the frontend.
    numeric_fields = {
        "epoch": int,
        "train_loss": float,
        "train_acc": float,
        "val_loss": float,
        "val_acc": float,
        "lr": float,
        "elapsed_s": float,
    }
    for row in rows:
        for field, caster in numeric_fields.items():
            if field in row and row[field] != "":
                try:
                    row[field] = caster(row[field])
                except ValueError:
                    pass
        if "is_best" in row:
            row["is_best"] = row["is_best"].strip().lower() == "true"

    return {"epochs": rows}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 25 MB)")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        result = inference.predict_file(tmp_path)
        result["filename"] = file.filename
        return result
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
