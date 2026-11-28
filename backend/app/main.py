import io
import json
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ML_DIR = BASE_DIR / "ml"
MODEL_PATH = ML_DIR / "digitai_cnn.keras"
ANALYTICS_PATH = ML_DIR / "analytics.json"

app = FastAPI(
    title="DigitAI API",
    description="Handwritten digit recognition backend powered by a Keras CNN trained on MNIST.",
    version="1.0.0",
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
_cached_analytics = None


def get_model():
    """Load the trained Keras CNN model lazily and cache it in memory."""
    global _cached_model
    if _cached_model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained CNN model not found. Run backend/ml/train_cnn.py first.",
            )
        import tensorflow as tf

        _cached_model = tf.keras.models.load_model(MODEL_PATH)
    return _cached_model


def get_analytics():
    """Load exported MNIST evaluation metrics JSON."""
    global _cached_analytics
    if _cached_analytics is None:
        if not ANALYTICS_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model analytics artifacts not found. Run backend/ml/train_cnn.py first.",
            )
        _cached_analytics = json.loads(ANALYTICS_PATH.read_text(encoding="utf-8"))
    return _cached_analytics


class PredictRequest(BaseModel):
    pixels: List[float] = Field(..., min_length=784, max_length=784)


def run_inference(grid_28x28: np.ndarray) -> dict:
    model = get_model()
    tensor = grid_28x28.astype("float32").reshape(1, 28, 28, 1)
    probs = model.predict(tensor, verbose=0)[0]
    predicted_digit = int(np.argmax(probs))
    confidence = float(probs[predicted_digit])
    return {
        "predicted_digit": predicted_digit,
        "confidence": round(confidence, 4),
        "probabilities": [round(float(p), 4) for p in probs],
        "model_version": "digitai-mnist-cnn-v1",
    }


@app.get("/api/health")
def health_check():
    """Return service health and model readiness."""
    return {
        "status": "ok",
        "service": "digitai-backend",
        "stage": 4,
        "model_ready": MODEL_PATH.exists(),
        "analytics_ready": ANALYTICS_PATH.exists(),
    }


@app.post("/api/predict")
def predict_from_pixels(payload: PredictRequest):
    """Predict handwritten digit (0-9) from a normalized 784-length 28x28 pixel array."""
    arr = np.clip(np.array(payload.pixels, dtype="float32"), 0.0, 1.0)
    return run_inference(arr)


@app.post("/api/predict-image")
async def predict_from_image(file: UploadFile = File(...)):
    """Predict handwritten digit (0-9) from an uploaded image file."""
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("L").resize((28, 28), Image.Resampling.LANCZOS)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image upload.") from exc

    arr = np.array(img, dtype="float32") / 255.0
    # Auto-invert if the uploaded image has a light background
    corners = np.mean([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    if corners > 0.5:
        arr = 1.0 - arr

    return run_inference(arr)


@app.get("/api/analytics")
def analytics_metrics():
    """Return CNN training history, confusion matrix, class metrics, and activation heatmaps."""
    return get_analytics()
