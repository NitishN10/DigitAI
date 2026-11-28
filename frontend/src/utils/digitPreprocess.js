/**
 * Client-side canvas preprocessing and blank/invalid validation for live preview.
 * Authoritative preprocessing and OOD-calibrated inference run identically on FastAPI.
 */

function computeOtsuThreshold(values) {
  const hist = new Array(256).fill(0);
  for (let i = 0; i < values.length; i++) {
    const bin = Math.max(0, Math.min(255, Math.round(values[i])));
    hist[bin]++;
  }
  const total = values.length;
  if (total === 0) return 0;

  let sumTotal = 0;
  for (let i = 0; i < 256; i++) sumTotal += i * hist[i];

  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let threshold = 0;

  for (let i = 0; i < 256; i++) {
    wB += hist[i];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += i * hist[i];
    const mB = sumB / wB;
    const mF = (sumTotal - sumB) / wF;
    const betweenVar = wB * wF * (mB - mF) * (mB - mF);
    if (betweenVar > maxVar) {
      maxVar = betweenVar;
      threshold = i;
    }
  }
  return threshold;
}

/**
 * Validate canvas ink before sending to the CNN and produce a centered 28x28 preview grid.
 */
export function extractMnistGrid(sourceCanvas) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const ctx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, w, h).data;

  const gray = new Float32Array(w * h);
  let minLum = 255;
  let maxLum = 0;
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    const lum = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
    gray[i] = lum;
    if (lum < minLum) minLum = lum;
    if (lum > maxLum) maxLum = lum;
  }

  if (maxLum - minLum < 18) {
    return {
      hasInk: false,
      status: 'blank',
      message: 'No digit detected. Please draw a digit.',
      grid28x28: new Array(784).fill(0),
    };
  }

  // Border polarity check
  const bw = Math.max(2, Math.round(w * 0.05));
  const borderSamples = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (y < bw || y >= h - bw || x < bw || x >= w - bw) {
        borderSamples.push(gray[y * w + x]);
      }
    }
  }
  borderSamples.sort((a, b) => a - b);
  const borderMed = borderSamples[Math.floor(borderSamples.length / 2)] || 0;
  const invert = borderMed > 127;

  const fg = new Float32Array(w * h);
  let peak = 0;
  for (let i = 0; i < w * h; i++) {
    const v = invert ? 255 - gray[i] : gray[i];
    fg[i] = v;
    if (v > peak) peak = v;
  }

  if (peak < 20) {
    return {
      hasInk: false,
      status: 'blank',
      message: 'No digit detected. Please draw a digit.',
      grid28x28: new Array(784).fill(0),
    };
  }

  for (let i = 0; i < fg.length; i++) fg[i] = (fg[i] / peak) * 255;
  const otsu = computeOtsuThreshold(fg);
  const fgThresh = Math.max(24, otsu * 0.5);

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  let fgCount = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (fg[y * w + x] >= fgThresh) {
        fgCount++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const minPixels = Math.max(8, Math.round(0.0012 * w * h));
  if (fgCount < minPixels || maxX < minX || maxY < minY) {
    return {
      hasInk: false,
      status: 'blank',
      message: 'No digit detected. Please draw a digit.',
      grid28x28: new Array(784).fill(0),
    };
  }

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  if (Math.max(boxW, boxH) < Math.max(4, Math.round(0.04 * Math.min(w, h)))) {
    return {
      hasInk: false,
      status: 'blank',
      message: 'No digit detected. Please draw a digit.',
      grid28x28: new Array(784).fill(0),
    };
  }

  // Aspect-ratio preserving resize to 20x20, then center-of-mass padding to 28x28
  const scale = 20 / Math.max(boxW, boxH);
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
  tCtx.drawImage(sourceCanvas, minX, minY, boxW, boxH, offsetX, offsetY, scaledW, scaledH);

  const scaledData = tCtx.getImageData(0, 0, 28, 28).data;
  const rawGrid = new Array(784).fill(0);
  let mass = 0;
  let sumX = 0;
  let sumY = 0;

  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const idx = (y * 28 + x) * 4;
      let val = (scaledData[idx] + scaledData[idx + 1] + scaledData[idx + 2]) / (3 * 255);
      if (invert) val = 1 - val;
      rawGrid[y * 28 + x] = val;
      mass += val;
      sumX += x * val;
      sumY += y * val;
    }
  }

  const grid28x28 = new Array(784).fill(0);
  if (mass > 0) {
    const shiftX = Math.max(-4, Math.min(4, Math.round(13.5 - sumX / mass)));
    const shiftY = Math.max(-4, Math.min(4, Math.round(13.5 - sumY / mass)));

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
    status: 'ok',
    message: 'Ready for prediction.',
    grid28x28,
  };
}

/**
 * Draw an uploaded image file onto the target canvas with clean contrast & polarity normalization.
 */
export function loadImageToCanvas(file, targetCanvas) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Invalid image. Please upload a handwritten digit.'));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error('Invalid image. Please upload a handwritten digit.'));
      img.onload = () => {
        const w = targetCanvas.width;
        const h = targetCanvas.height;
        const ctx = targetCanvas.getContext('2d', { willReadFrequently: true });

        // First render onto an offscreen canvas using natural image ratio
        const off = document.createElement('canvas');
        off.width = w;
        off.height = h;
        const offCtx = off.getContext('2d', { willReadFrequently: true });

        // Detect transparent PNG ink color before compositing
        const probe = document.createElement('canvas');
        probe.width = Math.min(img.width, 128);
        probe.height = Math.min(img.height, 128);
        const pCtx = probe.getContext('2d', { willReadFrequently: true });
        pCtx.drawImage(img, 0, 0, probe.width, probe.height);
        const pData = pCtx.getImageData(0, 0, probe.width, probe.height).data;

        let opaqueLumSum = 0;
        let opaqueCount = 0;
        let hasTransparency = false;
        for (let i = 0; i < pData.length; i += 4) {
          if (pData[i + 3] < 230) hasTransparency = true;
          if (pData[i + 3] > 50) {
            opaqueLumSum += 0.299 * pData[i] + 0.587 * pData[i + 1] + 0.114 * pData[i + 2];
            opaqueCount++;
          }
        }
        const transparentBg =
          hasTransparency && opaqueCount > 0 && opaqueLumSum / opaqueCount < 128
            ? '#ffffff'
            : '#000000';

        offCtx.fillStyle = transparentBg;
        offCtx.fillRect(0, 0, w, h);

        const pad = 16;
        const avail = Math.min(w, h) - pad * 2;
        const ratio = Math.min(avail / img.width, avail / img.height);
        const drawW = img.width * ratio;
        const drawH = img.height * ratio;
        const dx = (w - drawW) / 2;
        const dy = (h - drawH) / 2;
        offCtx.drawImage(img, dx, dy, drawW, drawH);

        const frame = offCtx.getImageData(0, 0, w, h);
        const d = frame.data;

        // Border ring median polarity detection inside the drawn image
        const x0 = Math.max(0, Math.floor(dx));
        const y0 = Math.max(0, Math.floor(dy));
        const x1 = Math.min(w - 1, Math.ceil(dx + drawW));
        const y1 = Math.min(h - 1, Math.ceil(dy + drawH));
        const borderVals = [];
        for (let x = x0; x <= x1; x++) {
          for (const y of [y0 + 1, Math.max(y0, y1 - 1)]) {
            const idx = (y * w + x) * 4;
            borderVals.push(0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2]);
          }
        }
        borderVals.sort((a, b) => a - b);
        const bgMed = borderVals.length ? borderVals[Math.floor(borderVals.length / 2)] : 0;
        const shouldInvert = bgMed > 127;

        const fgVals = new Float32Array(w * h);
        let peak = 0;
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const inImg = x >= dx && x <= dx + drawW && y >= dy && y <= dy + drawH;
            if (!inImg) {
              fgVals[y * w + x] = 0;
              continue;
            }
            const i = (y * w + x) * 4;
            let lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
            if (shouldInvert) lum = 255 - lum;
            fgVals[y * w + x] = lum;
            if (lum > peak) peak = lum;
          }
        }

        // Subtract background floor & clean noise via Otsu
        const bgFloor = shouldInvert ? 255 - bgMed : bgMed;
        let normPeak = 0;
        for (let i = 0; i < fgVals.length; i++) {
          const v = Math.max(0, fgVals[i] - Math.max(0, bgFloor * 0.9));
          fgVals[i] = v;
          if (v > normPeak) normPeak = v;
        }

        if (normPeak < 18) {
          ctx.fillStyle = '#000000';
          ctx.fillRect(0, 0, w, h);
          resolve({ inverted: shouldInvert, blank: true });
          return;
        }

        for (let i = 0; i < fgVals.length; i++) fgVals[i] = (fgVals[i] / normPeak) * 255;
        const otsu = computeOtsuThreshold(fgVals);
        const cutoff = Math.max(18, otsu * 0.42);

        for (let i = 0; i < w * h; i++) {
          const clean = fgVals[i] >= cutoff ? Math.min(255, Math.round(fgVals[i])) : 0;
          const p = i * 4;
          d[p] = clean;
          d[p + 1] = clean;
          d[p + 2] = clean;
          d[p + 3] = 255;
        }

        ctx.putImageData(frame, 0, 0);
        resolve({ inverted: shouldInvert, blank: false });
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

/**
 * Invert luminance on the drawing canvas.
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
