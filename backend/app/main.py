import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.ml.ood import evaluate_prediction_with_ood
from backend.ml.preprocess import (
    decode_base64_image,
    preprocess_flat_pixels,
    preprocess_image_bytes,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ML_DIR = BASE_DIR / "ml"
MODEL_PATH = ML_DIR / "digitai_cnn.keras"
OOD_STATS_PATH = ML_DIR / "ood_stats.json"
ANALYTICS_PATH = ML_DIR / "analytics.json"

app = FastAPI(
    title="DigitAI API",
    description="Handwritten digit recognition backend powered by a calibrated Keras CNN trained on MNIST.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_cached_model = None
_cached_probe = None
_cached_model_mtime: Optional[float] = None
_cached_ood_stats = None
_cached_ood_mtime: Optional[float] = None
_cached_analytics = None
_cached_analytics_mtime: Optional[float] = None


def get_probe_model():
    """Load the trained Keras CNN and expose penultimate features + logits in one pass."""
    global _cached_model, _cached_probe, _cached_model_mtime
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained CNN model not found. Run backend/ml/train_cnn.py first.",
        )
    mtime = MODEL_PATH.stat().st_mtime
    if _cached_probe is None or _cached_model_mtime != mtime:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODEL_PATH)
        _cached_model = model
        _cached_probe = tf.keras.Model(
            inputs=model.input,
            outputs=[
                model.get_layer("penultimate").output,
                model.get_layer("logits").output,
            ],
        )
        _cached_model_mtime = mtime
    return _cached_probe


def get_ood_stats():
    """Load calibrated temperature and feature-space OOD thresholds."""
    global _cached_ood_stats, _cached_ood_mtime
    if not OOD_STATS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="OOD calibration statistics not found. Run backend/ml/train_cnn.py first.",
        )
    mtime = OOD_STATS_PATH.stat().st_mtime
    if _cached_ood_stats is None or _cached_ood_mtime != mtime:
        _cached_ood_stats = json.loads(OOD_STATS_PATH.read_text(encoding="utf-8"))
        _cached_ood_mtime = mtime
    return _cached_ood_stats


def get_analytics():
    """Load real MNIST evaluation metrics JSON."""
    global _cached_analytics, _cached_analytics_mtime
    if not ANALYTICS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model analytics artifacts not found. Run backend/ml/train_cnn.py first.",
        )
    mtime = ANALYTICS_PATH.stat().st_mtime
    if _cached_analytics is None or _cached_analytics_mtime != mtime:
        _cached_analytics = json.loads(ANALYTICS_PATH.read_text(encoding="utf-8"))
        _cached_analytics_mtime = mtime
    return _cached_analytics


class PredictRequest(BaseModel):
    pixels: Optional[List[float]] = None
    image_base64: Optional[str] = None
    source: str = "canvas"


def run_validated_inference(prep_result) -> dict:
    """Reject blank/invalid inputs before inference; apply OOD & calibration on CNN output."""
    if prep_result.status != "ok" or prep_result.grid_28x28 is None:
        return {
            "status": prep_result.status,
            "accepted": False,
            "predicted_digit": None,
            "confidence": 0.0,
            "probabilities": [0.0] * 10,
            "preprocessed_28x28": None,
            "message": prep_result.message,
            "diagnostics": prep_result.diagnostics or {},
            "model_version": "digitai-mnist-cnn-v2",
        }

    probe_model = get_probe_model()
    ood_stats = get_ood_stats()

    tensor = prep_result.grid_28x28.reshape(1, 28, 28, 1)
    features, logits = probe_model.predict(tensor, verbose=0)
    decision = evaluate_prediction_with_ood(logits[0], features[0], ood_stats)

    return {
        "status": decision.status,
        "accepted": decision.accepted,
        "predicted_digit": decision.predicted_digit,
        "confidence": decision.confidence,
        "probabilities": decision.probabilities,
        "preprocessed_28x28": [round(float(v), 4) for v in prep_result.grid_28x28.flatten()],
        "message": decision.message,
        "metrics": decision.metrics,
        "diagnostics": prep_result.diagnostics or {},
        "model_version": "digitai-mnist-cnn-v2",
    }


@app.get("/api/health")
def health_check():
    """Return service health and model readiness."""
    return {
        "status": "ok",
        "service": "digitai-backend",
        "stage": 4,
        "model_ready": MODEL_PATH.exists(),
        "ood_ready": OOD_STATS_PATH.exists(),
        "analytics_ready": ANALYTICS_PATH.exists(),
    }


@app.post("/api/predict")
def predict_digit(payload: PredictRequest):
    """Predict handwritten digit (0-9) from a canvas image (preferred) or 784 pixel array."""
    if payload.image_base64:
        try:
            raw_bytes = decode_base64_image(payload.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc
        prep = preprocess_image_bytes(raw_bytes, source_kind=payload.source or "canvas")
        return run_validated_inference(prep)

    if payload.pixels is not None:
        if len(payload.pixels) != 784:
            raise HTTPException(status_code=422, detail="pixels must contain exactly 784 values.")
        prep = preprocess_flat_pixels(payload.pixels)
        return run_validated_inference(prep)

    raise HTTPException(status_code=422, detail="Provide either image_base64 or pixels.")


@app.post("/api/predict-image")
async def predict_from_image(file: UploadFile = File(...)):
    """Predict handwritten digit (0-9) from an uploaded PNG/JPG/JPEG/WEBP image file."""
    contents = await file.read()
    if not contents:
        return {
            "status": "invalid",
            "accepted": False,
            "predicted_digit": None,
            "confidence": 0.0,
            "probabilities": [0.0] * 10,
            "preprocessed_28x28": None,
            "message": "Invalid image. Please upload a handwritten digit.",
            "model_version": "digitai-mnist-cnn-v2",
        }
    prep = preprocess_image_bytes(contents, source_kind="upload")
    return run_validated_inference(prep)


@app.get("/api/analytics")
def analytics_metrics():
    """Return real CNN training history, confusion matrix, class metrics, and activation heatmaps."""
    return get_analytics()
