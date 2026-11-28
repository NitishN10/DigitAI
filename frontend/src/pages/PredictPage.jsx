import { useEffect, useRef, useState } from 'react';
import Navbar from '../components/Navbar';
import {
  extractMnistGrid,
  invertCanvasColors,
  loadImageToCanvas,
} from '../utils/digitPreprocess';
import { predictDigit } from '../services/api';
import '../styles/homepage.css';
import '../styles/predict.css';

const CANVAS_SIZE = 280;
const INITIAL_PROBS = new Array(10).fill(0);

export default function PredictPage() {
  const canvasRef = useRef(null);
  const previewCanvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const isDrawingRef = useRef(false);
  const lastPosRef = useRef({ x: 0, y: 0 });

  const [tool, setTool] = useState('draw'); // 'draw' | 'erase'
  const [brushSize, setBrushSize] = useState(20);
  const [hasStroke, setHasStroke] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [statusNote, setStatusNote] = useState('Draw a digit (0-9) or upload an image.');
  const [result, setResult] = useState(null);

  // Initialize blank black MNIST canvas
  useEffect(() => {
    clearCanvas();
  }, []);

  function clearCanvas() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    const preview = previewCanvasRef.current;
    if (preview) {
      const pCtx = preview.getContext('2d');
      pCtx.fillStyle = '#000000';
      pCtx.fillRect(0, 0, 28, 28);
    }

    setHasStroke(false);
    setResult(null);
    setStatusNote('Canvas cleared. Draw a digit (0-9) or upload an image.');
  }

  function render28x28Preview(grid28x28) {
    const preview = previewCanvasRef.current;
    if (!preview) return;
    const ctx = preview.getContext('2d');
    const imgData = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(grid28x28[i] * 255);
      const p = i * 4;
      imgData.data[p] = v;
      imgData.data[p + 1] = v;
      imgData.data[p + 2] = v;
      imgData.data[p + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function getCanvasCoords(e) {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  function handlePointerDown(e) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.setPointerCapture(e.pointerId);
    const pos = getCanvasCoords(e);
    isDrawingRef.current = true;
    lastPosRef.current = pos;

    const ctx = canvas.getContext('2d');
    ctx.fillStyle = tool === 'erase' ? '#000000' : '#ffffff';
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, (tool === 'erase' ? brushSize * 1.25 : brushSize) / 2, 0, Math.PI * 2);
    ctx.fill();

    setHasStroke(true);
  }

  function handlePointerMove(e) {
    if (!isDrawingRef.current) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const pos = getCanvasCoords(e);
    const ctx = canvas.getContext('2d');

    ctx.strokeStyle = tool === 'erase' ? '#000000' : '#ffffff';
    ctx.lineWidth = tool === 'erase' ? brushSize * 1.25 : brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(lastPosRef.current.x, lastPosRef.current.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();

    lastPosRef.current = pos;
    setHasStroke(true);
  }

  function handlePointerUp(e) {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    const canvas = canvasRef.current;
    if (canvas && canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
    if (canvas) {
      const { grid28x28, hasInk } = extractMnistGrid(canvas);
      setHasStroke(hasInk);
      render28x28Preview(grid28x28);
    }
  }

  async function handleFileSelect(file) {
    if (!file || !canvasRef.current) return;
    if (!file.type.startsWith('image/')) {
      setStatusNote('Please upload a valid PNG, JPG, or WEBP digit image.');
      return;
    }
    try {
      const { inverted } = await loadImageToCanvas(file, canvasRef.current);
      const { grid28x28, hasInk } = extractMnistGrid(canvasRef.current);
      setHasStroke(hasInk);
      render28x28Preview(grid28x28);
      setResult(null);
      setStatusNote(
        inverted
          ? `Loaded "${file.name}" (auto-inverted light background). Click PREDICT >.`
          : `Loaded "${file.name}". Click PREDICT >.`
      );
    } catch (err) {
      setStatusNote(err.message || 'Could not load image.');
    }
  }

  function handleInvert() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    invertCanvasColors(canvas);
    const { grid28x28, hasInk } = extractMnistGrid(canvas);
    setHasStroke(hasInk);
    render28x28Preview(grid28x28);
    setResult(null);
    setStatusNote('Canvas polarity inverted.');
  }

  async function handlePredict() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { hasInk, grid28x28 } = extractMnistGrid(canvas);
    render28x28Preview(grid28x28);

    if (!hasInk) {
      setHasStroke(false);
      setStatusNote('No ink detected. Draw a digit or upload an image first.');
      return;
    }

    setIsPredicting(true);
    setStatusNote('Running 28x28 preprocessing and inference...');
    const prediction = await predictDigit(grid28x28);
    setResult(prediction);
    setIsPredicting(false);
    setStatusNote(
      prediction.source === 'cnn-api'
        ? 'Prediction returned by FastAPI CNN model.'
        : 'Stage 2 local preview inference active (Stage 4 CNN connects via /api/predict).'
    );
  }

  const probabilities = result ? result.probabilities : INITIAL_PROBS;

  return (
    <div className="page-viewport">
      <main className="site-container">
        <Navbar />

        <section className="predict-shell">
          <div className="predict-header">
            <div className="hero-breadcrumb">
              <span className="breadcrumb-prompt">&gt;</span>
              <span className="breadcrumb-brand">digitai</span>
              <span className="breadcrumb-slash">/</span>
              <span className="breadcrumb-topic">prediction workspace</span>
            </div>
            <h1 className="predict-title">
              Draw or upload a <span className="headline-orange">handwritten digit.</span>
            </h1>
            <p className="predict-subtitle">{statusNote}</p>
          </div>

          <div className="predict-grid">
            {/* Left Column: Canvas & Tools */}
            <div className="predict-canvas-panel">
              <div className="panel-bar">
                <span className="panel-tag">INPUT CANVAS · 280×280</span>
                <div className="tool-switch" role="group" aria-label="Drawing tools">
                  <button
                    type="button"
                    className={`tool-btn ${tool === 'draw' ? 'is-active' : ''}`}
                    onClick={() => setTool('draw')}
                  >
                    DRAW
                  </button>
                  <button
                    type="button"
                    className={`tool-btn ${tool === 'erase' ? 'is-active' : ''}`}
                    onClick={() => setTool('erase')}
                  >
                    ERASER
                  </button>
                  <button type="button" className="tool-btn" onClick={handleInvert}>
                    INVERT
                  </button>
                  <button type="button" className="tool-btn" onClick={clearCanvas}>
                    CLEAR
                  </button>
                </div>
              </div>

              <div
                className={`canvas-stage ${isDraggingFile ? 'is-dragging' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDraggingFile(true);
                }}
                onDragLeave={() => setIsDraggingFile(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDraggingFile(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) handleFileSelect(file);
                }}
              >
                <canvas
                  ref={canvasRef}
                  width={CANVAS_SIZE}
                  height={CANVAS_SIZE}
                  className={`digit-canvas ${tool === 'erase' ? 'cursor-erase' : 'cursor-draw'}`}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                  onPointerCancel={handlePointerUp}
                />
                {!hasStroke && (
                  <div className="canvas-hint" aria-hidden="true">
                    DRAW DIGIT HERE OR DROP IMAGE
                  </div>
                )}
              </div>

              <div className="canvas-controls-footer">
                <label className="brush-control">
                  <span className="brush-label">STROKE {brushSize}PX</span>
                  <input
                    type="range"
                    min="10"
                    max="32"
                    step="2"
                    value={brushSize}
                    onChange={(e) => setBrushSize(Number(e.target.value))}
                  />
                </label>

                <div className="action-row">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="sr-only"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) handleFileSelect(file);
                      e.target.value = '';
                    }}
                  />
                  <button
                    type="button"
                    className="secondary-btn"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    UPLOAD IMAGE
                  </button>
                  <button
                    type="button"
                    className="hero-cta-button"
                    onClick={handlePredict}
                    disabled={isPredicting}
                  >
                    {isPredicting ? 'PREDICTING...' : 'PREDICT >'}
                  </button>
                </div>
              </div>
            </div>

            {/* Right Column: 28x28 Preview, Predicted Digit & Confidence Scores */}
            <div className="predict-output-panel">
              <div className="panel-bar">
                <span className="panel-tag">MODEL OUTPUT · CLASSES 0–9</span>
                <span className="source-badge">
                  {result?.source === 'cnn-api' ? 'CNN LIVE' : 'STAGE 2 PREVIEW'}
                </span>
              </div>

              <div className="prediction-summary">
                <div className="predicted-digit-box">
                  <span className="summary-label">PREDICTED</span>
                  <span className="predicted-digit-value">
                    {result ? result.predicted_digit : '—'}
                  </span>
                </div>

                <div className="confidence-box">
                  <span className="summary-label">CONFIDENCE SCORE</span>
                  <span className="confidence-value">
                    {result ? `${(result.confidence * 100).toFixed(1)}%` : '0.0%'}
                  </span>
                  <span className="confidence-sub">
                    {result ? 'Top softmax probability' : 'Awaiting input'}
                  </span>
                </div>

                <div className="mnist-preview-box">
                  <span className="summary-label">28×28 INPUT</span>
                  <canvas
                    ref={previewCanvasRef}
                    width={28}
                    height={28}
                    className="mnist-preview-canvas"
                  />
                </div>
              </div>

              <div className="probability-list" aria-label="Confidence distribution">
                {probabilities.map((prob, digit) => {
                  const pct = (prob * 100).toFixed(1);
                  const isTop = result && result.predicted_digit === digit;
                  return (
                    <div
                      key={digit}
                      className={`prob-row ${isTop ? 'is-top' : ''}`}
                    >
                      <span className="prob-digit">{digit}</span>
                      <div className="prob-track">
                        <div
                          className="prob-fill"
                          style={{ width: `${Math.max(0, Math.min(100, prob * 100))}%` }}
                        />
                      </div>
                      <span className="prob-pct">{pct}%</span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
