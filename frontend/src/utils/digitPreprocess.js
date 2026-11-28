/**
 * Preprocess a drawing canvas into a centered 28x28 MNIST-style normalized array [0..1].
 * Matches MNIST convention: white foreground (1.0) on black background (0.0),
 * bounding-box scaled to 20x20 and centered by center-of-mass into 28x28.
 */
export function extractMnistGrid(sourceCanvas) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const ctx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, w, h).data;

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const lum = (imgData[idx] + imgData[idx + 1] + imgData[idx + 2]) / 3;
      if (lum > 20) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return {
      hasInk: false,
      grid28x28: new Array(784).fill(0),
    };
  }

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;

  // Scale bounding box to fit within 20x20 preserving aspect ratio
  const targetBox = 20;
  const scale = targetBox / Math.max(boxW, boxH);
  const scaledW = Math.max(1, Math.round(boxW * scale));
  const scaledH = Math.max(1, Math.round(boxH * scale));

  const tempCanvas = document.createElement('canvas');
  tempCanvas.width = 28;
  tempCanvas.height = 28;
  const tCtx = tempCanvas.getContext('2d', { willReadFrequently: true });
  tCtx.fillStyle = '#000000';
  tCtx.fillRect(0, 0, 28, 28);

  const offsetX = Math.round((28 - scaledW) / 2);
  const offsetY = Math.round((28 - scaledH) / 2);
  tCtx.imageSmoothingEnabled = true;
  tCtx.imageSmoothingQuality = 'high';
  tCtx.drawImage(
    sourceCanvas,
    minX,
    minY,
    boxW,
    boxH,
    offsetX,
    offsetY,
    scaledW,
    scaledH
  );

  const scaledData = tCtx.getImageData(0, 0, 28, 28).data;
  const rawGrid = new Array(784).fill(0);
  let mass = 0;
  let sumX = 0;
  let sumY = 0;

  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const idx = (y * 28 + x) * 4;
      const val = (scaledData[idx] + scaledData[idx + 1] + scaledData[idx + 2]) / (3 * 255);
      rawGrid[y * 28 + x] = val;
      mass += val;
      sumX += x * val;
      sumY += y * val;
    }
  }

  // Shift by center-of-mass toward (13.5, 13.5)
  const grid28x28 = new Array(784).fill(0);
  if (mass > 0) {
    const shiftX = Math.round(13.5 - sumX / mass);
    const shiftY = Math.round(13.5 - sumY / mass);

    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const srcX = x - shiftX;
        const srcY = y - shiftY;
        if (srcX >= 0 && srcX < 28 && srcY >= 0 && srcY < 28) {
          grid28x28[y * 28 + x] = Number(rawGrid[srcY * 28 + srcX].toFixed(4));
        }
      }
    }
  }

  return {
    hasInk: true,
    grid28x28,
  };
}

/**
 * Draw an uploaded image file onto the target canvas, normalizing polarity
 * so digits appear as white ink on a black MNIST-compatible canvas.
 */
export function loadImageToCanvas(file, targetCanvas) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error('Unsupported or corrupt image file.'));
      img.onload = () => {
        const w = targetCanvas.width;
        const h = targetCanvas.height;
        const ctx = targetCanvas.getContext('2d', { willReadFrequently: true });

        // Draw onto an offscreen canvas first to inspect background brightness
        const off = document.createElement('canvas');
        off.width = w;
        off.height = h;
        const offCtx = off.getContext('2d', { willReadFrequently: true });
        offCtx.fillStyle = '#000000';
        offCtx.fillRect(0, 0, w, h);

        const pad = 24;
        const avail = Math.min(w, h) - pad * 2;
        const ratio = Math.min(avail / img.width, avail / img.height);
        const drawW = img.width * ratio;
        const drawH = img.height * ratio;
        const dx = (w - drawW) / 2;
        const dy = (h - drawH) / 2;

        offCtx.drawImage(img, dx, dy, drawW, drawH);
        const frame = offCtx.getImageData(0, 0, w, h);
        const d = frame.data;

        // Sample border pixels inside the drawn image area to detect light backgrounds
        let cornerLumSum = 0;
        let samples = 0;
        const samplePts = [
          [Math.floor(dx + 2), Math.floor(dy + 2)],
          [Math.floor(dx + drawW - 2), Math.floor(dy + 2)],
          [Math.floor(dx + 2), Math.floor(dy + drawH - 2)],
          [Math.floor(dx + drawW - 2), Math.floor(dy + drawH - 2)],
        ];
        for (const [sx, sy] of samplePts) {
          if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
            const i = (sy * w + sx) * 4;
            cornerLumSum += (d[i] + d[i + 1] + d[i + 2]) / 3;
            samples++;
          }
        }
        const shouldInvert = samples > 0 && cornerLumSum / samples > 128;

        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const i = (y * w + x) * 4;
            const inImage = x >= dx && x <= dx + drawW && y >= dy && y <= dy + drawH;
            if (!inImage) {
              d[i] = 0;
              d[i + 1] = 0;
              d[i + 2] = 0;
              d[i + 3] = 255;
              continue;
            }
            let lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
            if (shouldInvert) lum = 255 - lum;
            // Contrast boost for clean digit strokes
            const clean = lum < 45 ? 0 : Math.min(255, Math.round(((lum - 45) / 210) * 255));
            d[i] = clean;
            d[i + 1] = clean;
            d[i + 2] = clean;
            d[i + 3] = 255;
          }
        }

        ctx.putImageData(frame, 0, 0);
        resolve({ inverted: shouldInvert });
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

/**
 * Invert the luminance on the drawing canvas (for user-uploaded images if needed).
 */
export function invertCanvasColors(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = frame.data;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = 255 - d[i];
    d[i + 1] = 255 - d[i + 1];
    d[i + 2] = 255 - d[i + 2];
  }
  ctx.putImageData(frame, 0, 0);
}

/**
 * Stage 2 local preview heuristic scorer on the 28x28 normalized grid.
 * Replaced automatically when the Stage 4 FastAPI CNN /api/predict endpoint is live.
 */
export function estimateDigitLocal(grid28x28) {
  const zoneMean = (x0, x1, y0, y1) => {
    let sum = 0;
    let count = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        sum += grid28x28[y * 28 + x];
        count++;
      }
    }
    return count > 0 ? sum / count : 0;
  };

  const top = zoneMean(4, 24, 3, 10);
  const mid = zoneMean(4, 24, 10, 18);
  const bot = zoneMean(4, 24, 18, 25);
  const left = zoneMean(3, 12, 4, 24);
  const center = zoneMean(11, 17, 4, 24);
  const right = zoneMean(16, 25, 4, 24);
  const topLeft = zoneMean(4, 14, 4, 14);
  const topRight = zoneMean(14, 24, 4, 14);
  const botLeft = zoneMean(4, 14, 14, 24);
  const botRight = zoneMean(14, 24, 14, 24);
  const centerHole = zoneMean(10, 18, 10, 18);
  const upperHole = zoneMean(10, 18, 7, 13);
  const lowerHole = zoneMean(10, 18, 15, 21);

  const aspectBias = center - (left + right) * 0.5;
  const hBalance = topRight - topLeft;
  const bBalance = botRight - botLeft;

  const logits = [
    // 0: hollow center, balanced top/bottom/left/right
    (left + right + top + bot) * 1.4 - centerHole * 2.8 - Math.abs(left - right) * 1.5,
    // 1: strong central vertical column, sparse sides
    center * 2.6 + aspectBias * 2.2 - (left + right) * 1.4,
    // 2: strong top & bottom, topRight > topLeft, botLeft > botRight
    top * 1.2 + bot * 1.5 + hBalance * 1.6 - bBalance * 1.4 - centerHole * 0.6,
    // 3: strong right side, top+mid+bot bars, sparse left
    right * 1.8 + (top + mid + bot) * 0.9 - left * 1.5,
    // 4: strong mid bar, topLeft + right column, weak bottom-left
    mid * 1.6 + topLeft * 1.4 + right * 1.2 - botLeft * 1.3 - bot * 0.5,
    // 5: strong top+mid+bot, topLeft > topRight, botRight > botLeft
    top * 1.1 + mid * 1.2 + bot * 1.1 - hBalance * 1.6 + bBalance * 1.5,
    // 6: strong left + bottom loop, weak topRight
    left * 1.6 + bot * 1.5 + botRight * 0.8 - topRight * 1.8 - lowerHole * 1.1,
    // 7: very strong top bar + topRight, weak bottom & mid-left
    top * 2.2 + topRight * 1.3 - bot * 1.1 - left * 0.9 - mid * 0.4,
    // 8: strong top, mid, bot, balanced left & right, two holes
    (top + mid + bot) * 1.3 + (left + right) * 0.8 - (upperHole + lowerHole) * 0.9 - Math.abs(left - right),
    // 9: strong top loop + right column, weak botLeft
    top * 1.5 + right * 1.6 + topLeft * 0.8 - botLeft * 1.8 - upperHole * 1.0,
  ];

  // Temperature-scaled softmax for readable confidence scores
  const temp = 3.2;
  const maxLogit = Math.max(...logits);
  const exps = logits.map((l) => Math.exp((l - maxLogit) * temp));
  const expSum = exps.reduce((a, b) => a + b, 0);
  const probabilities = exps.map((e) => Number((e / expSum).toFixed(4)));

  let predictedDigit = 0;
  let bestProb = -1;
  probabilities.forEach((p, idx) => {
    if (p > bestProb) {
      bestProb = p;
      predictedDigit = idx;
    }
  });

  return {
    predicted_digit: predictedDigit,
    confidence: bestProb,
    probabilities,
  };
}
