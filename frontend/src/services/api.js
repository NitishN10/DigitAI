const API_BASES = ['/api', 'http://127.0.0.1:8000/api'];

async function postJsonWithFallback(path, body) {
  for (const base of API_BASES) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 4500);
    try {
      const res = await fetch(`${base}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      clearTimeout(timeoutId);
      if (res.ok) {
        return await res.json();
      }
    } catch {
      clearTimeout(timeoutId);
    }
  }
  return null;
}

async function postFormWithFallback(path, formData) {
  for (const base of API_BASES) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 5000);
    try {
      const res = await fetch(`${base}${path}`, {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });
      clearTimeout(timeoutId);
      if (res.ok) {
        return await res.json();
      }
    } catch {
      clearTimeout(timeoutId);
    }
  }
  return null;
}

async function getJsonWithFallback(path) {
  for (const base of API_BASES) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 3000);
    try {
      const res = await fetch(`${base}${path}`, { signal: controller.signal });
      clearTimeout(timeoutId);
      if (res.ok) {
        return await res.json();
      }
    } catch {
      clearTimeout(timeoutId);
    }
  }
  return null;
}

/**
 * Send raw canvas PNG image to FastAPI so canvas drawings and uploads use the exact same
 * backend MNIST preprocessing, calibration, and OOD rejection pipeline.
 */
export async function predictCanvasImage(imageBase64, sourceKind = 'canvas') {
  const data = await postJsonWithFallback('/predict', {
    image_base64: imageBase64,
    source: sourceKind,
  });

  if (!data) {
    return {
      status: 'error',
      accepted: false,
      predicted_digit: null,
      confidence: 0,
      probabilities: new Array(10).fill(0),
      preprocessed_28x28: null,
      message: 'Backend inference server is unreachable. Start FastAPI on port 8000.',
      source: 'offline',
    };
  }

  return {
    ...data,
    source: 'cnn-api',
  };
}

/**
 * Send an uploaded image file (PNG/JPG/JPEG/WEBP) directly to FastAPI /api/predict-image.
 */
export async function predictUploadedFile(file) {
  const formData = new FormData();
  formData.append('file', file);
  const data = await postFormWithFallback('/predict-image', formData);

  if (!data) {
    return {
      status: 'error',
      accepted: false,
      predicted_digit: null,
      confidence: 0,
      probabilities: new Array(10).fill(0),
      preprocessed_28x28: null,
      message: 'Backend inference server is unreachable. Start FastAPI on port 8000.',
      source: 'offline',
    };
  }

  return {
    ...data,
    source: 'cnn-api',
  };
}

/**
 * Fetch real CNN evaluation metrics from FastAPI GET /api/analytics.
 */
export async function fetchAnalytics() {
  const data = await getJsonWithFallback('/analytics');
  if (data && data.summary && Array.isArray(data.history) && Array.isArray(data.confusion_matrix)) {
    return {
      ...data,
      source: 'cnn-api',
    };
  }
  return null;
}
