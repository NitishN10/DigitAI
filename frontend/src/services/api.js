import { estimateDigitLocal } from '../utils/digitPreprocess';
import { BASELINE_ANALYTICS } from '../data/baselineAnalytics';

const API_BASES = ['/api', 'http://127.0.0.1:8000/api'];

async function postJsonWithFallback(path, body) {
  for (const base of API_BASES) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 3000);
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

async function getJsonWithFallback(path) {
  for (const base of API_BASES) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 2500);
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
 * Send a normalized 28x28 pixel grid to the FastAPI CNN backend when available.
 * Falls back to local preview inference if the backend server is offline.
 */
export async function predictDigit(grid28x28) {
  const data = await postJsonWithFallback('/predict', { pixels: grid28x28 });
  if (
    data &&
    typeof data.predicted_digit === 'number' &&
    Array.isArray(data.probabilities) &&
    data.probabilities.length === 10
  ) {
    return {
      ...data,
      source: 'cnn-api',
    };
  }

  return {
    ...estimateDigitLocal(grid28x28),
    source: 'stage2-local',
  };
}

/**
 * Fetch CNN evaluation metrics from FastAPI GET /api/analytics when available.
 * Falls back to Stage 3 baseline MNIST metrics if the backend server is offline.
 */
export async function fetchAnalytics() {
  const data = await getJsonWithFallback('/analytics');
  if (data && data.summary && Array.isArray(data.history) && Array.isArray(data.confusion_matrix)) {
    return {
      ...data,
      source: 'cnn-api',
    };
  }

  return BASELINE_ANALYTICS;
}
