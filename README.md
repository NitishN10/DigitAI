# DigitAI

Handwritten digit recognition system powered by a TensorFlow/Keras Convolutional Neural Network (CNN) trained on MNIST.

## Architecture
- **Frontend:** React + Vite + CSS (`frontend/`)
- **Backend:** Python + FastAPI (`backend/`)
- **ML Framework:** TensorFlow / Keras (`backend/ml/train_cnn.py`)

## Features
- **Homepage (`/`):** UnoRouter-inspired dark dotted-grid layout with animated DigitAI pixel logo, pixel-style display typography, cyan/magenta pixel artwork, and project statistics.
- **Prediction (`/predict`):** 280×280 drawing canvas with draw, eraser, stroke size, invert, clear, image upload (drag-and-drop or picker), live 28×28 center-of-mass MNIST preprocessing preview, and 0–9 softmax confidence distribution.
- **Analytics (`/analytics`):** Interactive training/validation accuracy and loss curves, 10×10 confusion matrix, per-digit convolutional activation heatmaps, and per-class precision/recall/F1 metrics.
- **About & How It Works (`/about`, `/how-it-works`):** Architecture specs, benchmark metrics, and layer-by-layer CNN pipeline.

## Setup & Run

### 1. Train the MNIST CNN (optional — pre-trained artifacts are included in `backend/ml/`)
```bash
backend/.venv/bin/python backend/ml/train_cnn.py
```

### 2. Start the FastAPI Backend
```bash
backend/.venv/bin/uvicorn backend.app.main:app --app-dir . --host 127.0.0.1 --port 8000
```

### 3. Start the React + Vite Frontend
```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

Open **http://localhost:5173/** in your browser.
