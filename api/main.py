"""FastAPI application: prediction, upload, retrain, health/uptime."""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "api"))

from db import (  # noqa: E402
    add_uploaded_image,
    create_training_run,
    finish_training_run,
    init_db,
    list_training_runs,
    list_uploaded_images,
)
from model import DEFAULT_MODEL_PATH, load_metadata, retrain_from_directories  # noqa: E402
from prediction import invalidate_model_cache, predict_image  # noqa: E402
from preprocessing import (  # noqa: E402
    CLASS_NAMES,
    class_distribution,
    merge_dataset_stats,
    save_uploaded_image,
)

APP_START = time.time()
RETRAIN_LOCK = threading.Lock()
RETRAIN_STATE = {"running": False, "last_result": None, "last_error": None}

TRAIN_DIR = PROJECT_ROOT / "data" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "test"
RETRAIN_DIR = PROJECT_ROOT / "data" / "retrain"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

app = FastAPI(
    title="Flower Image Classifier API",
    description="MLOps pipeline for flower image classification with prediction and retraining.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict
    top_k: list


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    uptime_seconds: float
    model_loaded: bool
    model_path: str
    timestamp: str


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    for d in (TRAIN_DIR, TEST_DIR, RETRAIN_DIR, UPLOAD_DIR):
        d.mkdir(parents=True, exist_ok=True)
        for c in CLASS_NAMES:
            (RETRAIN_DIR / c).mkdir(parents=True, exist_ok=True)
            (UPLOAD_DIR / c).mkdir(parents=True, exist_ok=True)
    # Warm the model in a background thread so first /predict is faster
    # and startup does not block health checks.
    def _warm():
        try:
            if DEFAULT_MODEL_PATH.exists():
                from prediction import get_model

                get_model(DEFAULT_MODEL_PATH, force_reload=True)
        except Exception:
            pass

    threading.Thread(target=_warm, daemon=True).start()


@app.get("/")
def root():
    return {
        "service": "Flower Image Classifier API",
        "docs": "/docs",
        "health": "/health",
        "endpoints": [
            "/predict",
            "/upload",
            "/retrain",
            "/metrics",
            "/dataset/stats",
            "/training-runs",
        ],
    }


@app.get("/health", response_model=HealthResponse)
def health():
    model_ok = DEFAULT_MODEL_PATH.exists()
    return HealthResponse(
        status="ok" if model_ok else "degraded",
        uptime_seconds=round(time.time() - APP_START, 2),
        model_loaded=model_ok,
        model_path=str(DEFAULT_MODEL_PATH),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/uptime")
def uptime():
    """Dedicated uptime endpoint for the UI."""
    return {
        "uptime_seconds": round(time.time() - APP_START, 2),
        "uptime_human": _format_uptime(time.time() - APP_START),
        "status": "online",
        "started_at": datetime.fromtimestamp(APP_START, tz=timezone.utc).isoformat(),
    }


def _format_uptime(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s"


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if not DEFAULT_MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model file missing. Train the model first.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    try:
        result = predict_image(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc
    return result


@app.post("/upload")
async def upload_retrain_data(
    files: List[UploadFile] = File(...),
    class_label: str = Form(...),
):
    """
    Upload bulk labeled images that will be used for retraining.
    Saves files under data/retrain/<class_label>/ and records rows in SQLite.
    """
    label = class_label.strip().lower()
    if label not in CLASS_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"class_label must be one of {CLASS_NAMES}",
        )

    saved = []
    errors = []
    dest_dir = RETRAIN_DIR / label
    dest_dir.mkdir(parents=True, exist_ok=True)

    for upload in files:
        try:
            raw = await upload.read()
            suffix = Path(upload.filename or "image.jpg").suffix or ".jpg"
            fname = f"{uuid.uuid4().hex}{suffix.lower()}"
            dest = dest_dir / fname
            path = save_uploaded_image(raw, dest)
            record = add_uploaded_image(upload.filename or fname, label, str(path))
            saved.append(record)
        except Exception as exc:
            errors.append({"filename": upload.filename, "error": str(exc)})

    return {
        "saved_count": len(saved),
        "saved": saved,
        "errors": errors,
        "class_label": label,
        "retrain_dir": str(dest_dir),
    }


@app.get("/uploads")
def get_uploads():
    return {"uploads": list_uploaded_images()}


@app.get("/dataset/stats")
def dataset_stats():
    train_counts = class_distribution(TRAIN_DIR)
    test_counts = class_distribution(TEST_DIR)
    retrain_counts = class_distribution(RETRAIN_DIR)
    combined = merge_dataset_stats(TRAIN_DIR, RETRAIN_DIR)
    return {
        "class_names": CLASS_NAMES,
        "train": train_counts,
        "test": test_counts,
        "retrain_uploads": retrain_counts,
        "combined_for_retrain": combined,
        "totals": {
            "train": sum(train_counts.values()),
            "test": sum(test_counts.values()),
            "retrain_uploads": sum(retrain_counts.values()),
            "combined_for_retrain": sum(combined.values()),
        },
    }


@app.get("/metrics")
def model_metrics():
    meta = load_metadata()
    return {
        "class_names": meta.get("class_names", CLASS_NAMES),
        "saved_at": meta.get("saved_at"),
        "metrics": meta.get("metrics", {}),
        "model_path": meta.get("model_path", str(DEFAULT_MODEL_PATH)),
        "retrain_state": RETRAIN_STATE,
    }


@app.get("/training-runs")
def training_runs():
    return {"runs": list_training_runs()}


def _run_retrain(run_id: int, epochs: int) -> None:
    RETRAIN_STATE["running"] = True
    RETRAIN_STATE["last_error"] = None
    try:
        metrics = retrain_from_directories(
            data_dirs=[TRAIN_DIR, RETRAIN_DIR],
            output_path=DEFAULT_MODEL_PATH,
            epochs=epochs,
            use_existing_as_pretrained=True,
        )
        invalidate_model_cache()
        finish_training_run(run_id, status="succeeded", metrics=metrics)
        RETRAIN_STATE["last_result"] = metrics
    except Exception as exc:
        finish_training_run(run_id, status="failed", message=str(exc))
        RETRAIN_STATE["last_error"] = str(exc)
    finally:
        RETRAIN_STATE["running"] = False
        RETRAIN_LOCK.release()


@app.post("/retrain")
def trigger_retrain(epochs: int = 3):
    """
    Trigger model retraining using original train data + uploaded retrain images.
    Uses the existing saved model as a pretrained starting point.
    Runs in a daemon thread so the API stays responsive for health/predict.
    """
    if epochs < 1 or epochs > 25:
        raise HTTPException(status_code=400, detail="epochs must be between 1 and 25")

    if not RETRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Retraining already in progress.")

    stats = class_distribution(RETRAIN_DIR)
    if sum(stats.values()) == 0 and not any(TRAIN_DIR.glob("**/*")):
        RETRAIN_LOCK.release()
        raise HTTPException(status_code=400, detail="No data available for retraining.")

    run_id = create_training_run(trigger="api_button")
    threading.Thread(target=_run_retrain, args=(run_id, epochs), daemon=True).start()
    return {
        "status": "started",
        "run_id": run_id,
        "epochs": epochs,
        "message": "Retraining started in the background. Poll /training-runs or /metrics.",
        "uploaded_counts": stats,
    }


@app.get("/retrain/status")
def retrain_status():
    return {
        "running": RETRAIN_STATE["running"],
        "last_result": RETRAIN_STATE["last_result"],
        "last_error": RETRAIN_STATE["last_error"],
        "recent_runs": list_training_runs(limit=5),
    }
