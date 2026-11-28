"""Confidence calibration (temperature scaling) and OOD rejection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature scaling."""
    scaled = logits / max(1e-3, float(temperature))
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Free-energy OOD score E(x) = -T * log(sum(exp(z / T))). Lower is more in-distribution."""
    t = max(1e-3, float(temperature))
    scaled = logits / t
    m = np.max(scaled, axis=-1, keepdims=True)
    lse = m[..., 0] + np.log(np.sum(np.exp(scaled - m), axis=-1))
    return -t * lse


def compute_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1]."""
    clipped = np.clip(probs, 1e-12, 1.0)
    ent = -np.sum(clipped * np.log(clipped), axis=-1)
    return ent / np.log(probs.shape[-1])


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) on predicted confidences."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype("float64")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Find scalar temperature T minimizing NLL on held-out validation logits."""
    best_t = 1.0
    best_nll = float("inf")
    # Coarse-to-fine grid search over T in [0.6, 4.0]
    for t in np.linspace(0.6, 4.0, 171):
        probs = softmax(val_logits, temperature=float(t))
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    lo = max(0.5, best_t - 0.1)
    hi = min(5.0, best_t + 0.1)
    for t in np.linspace(lo, hi, 101):
        probs = softmax(val_logits, temperature=float(t))
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    return round(best_t, 4)


def compute_mahalanobis_distances(
    features: np.ndarray,
    class_means: np.ndarray,
    precision_matrix: np.ndarray,
) -> np.ndarray:
    """Compute minimum Mahalanobis distance across the 10 class centroids."""
    # features: (N, D), class_means: (10, D), precision_matrix: (D, D)
    dists = np.zeros((features.shape[0], class_means.shape[0]), dtype="float64")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for c in range(class_means.shape[0]):
            diff = features - class_means[c]
            quad = np.sum((diff @ precision_matrix) * diff, axis=1)
            dists[:, c] = np.sqrt(np.maximum(quad, 0.0))
    return np.min(dists, axis=1)


def compute_cosine_similarities(
    features: np.ndarray,
    norm_centroids: np.ndarray,
) -> np.ndarray:
    """Compute maximum cosine similarity to the 10 normalized class centroids."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    feat_norm = features / np.maximum(norms, 1e-8)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = feat_norm @ norm_centroids.T
    return np.max(sims, axis=1)


@dataclass
class OODDecision:
    status: str  # "accepted" | "uncertain" | "rejected_ood"
    accepted: bool
    predicted_digit: int | None
    confidence: float
    probabilities: list[float]
    message: str
    metrics: Dict[str, Any]


def evaluate_prediction_with_ood(
    logits: np.ndarray,
    features: np.ndarray,
    ood_stats: Dict[str, Any],
) -> OODDecision:
    """Apply temperature calibration and multi-signal OOD/uncertainty rejection."""
    temperature = float(ood_stats["temperature"])
    class_means = np.array(ood_stats["class_means"], dtype="float64")
    precision_matrix = np.array(ood_stats["precision_matrix"], dtype="float64")
    norm_centroids = np.array(ood_stats["norm_centroids"], dtype="float64")
    thresholds = ood_stats["thresholds"]

    logits_2d = logits.reshape(1, -1).astype("float64")
    feat_2d = features.reshape(1, -1).astype("float64")

    probs = softmax(logits_2d, temperature=temperature)[0]
    sorted_probs = np.sort(probs)[::-1]
    top1_prob = float(sorted_probs[0])
    top2_prob = float(sorted_probs[1])
    margin = top1_prob - top2_prob
    predicted_digit = int(np.argmax(probs))

    energy = float(compute_energy(logits_2d, temperature=temperature)[0])
    entropy_norm = float(compute_normalized_entropy(probs.reshape(1, -1))[0])
    mahalanobis = float(compute_mahalanobis_distances(feat_2d, class_means, precision_matrix)[0])
    cosine_sim = float(compute_cosine_similarities(feat_2d, norm_centroids)[0])

    max_mahalanobis = float(thresholds["max_mahalanobis"])
    min_cosine = float(thresholds["min_cosine"])
    max_energy = float(thresholds["max_energy"])
    min_confidence = float(thresholds["min_confidence"])
    max_entropy = float(thresholds["max_entropy"])
    min_margin = float(thresholds["min_margin"])

    metrics = {
        "mahalanobis_distance": round(mahalanobis, 3),
        "cosine_similarity": round(cosine_sim, 4),
        "energy_score": round(energy, 3),
        "normalized_entropy": round(entropy_norm, 4),
        "top2_margin": round(margin, 4),
        "temperature": round(temperature, 4),
    }

    # Check feature-space / energy OOD signals first
    ood_triggers = []
    if mahalanobis > max_mahalanobis:
        ood_triggers.append("feature_distance")
    if cosine_sim < min_cosine:
        ood_triggers.append("centroid_similarity")
    if energy > max_energy:
        ood_triggers.append("logit_energy")

    # Strong OOD signal (e.g. non-digit symbol, scribble, unfamiliar shape)
    if len(ood_triggers) >= 2 or mahalanobis > max_mahalanobis * 1.18 or cosine_sim < (min_cosine - 0.08):
        return OODDecision(
            status="rejected_ood",
            accepted=False,
            predicted_digit=None,
            confidence=round(top1_prob, 4),
            probabilities=[round(float(p), 4) for p in probs],
            message="Unable to recognize this input. Please draw a single digit (0-9).",
            metrics={**metrics, "triggers": ood_triggers},
        )

    # Ambiguous or low-confidence digit prediction
    uncertain_triggers = list(ood_triggers)
    if top1_prob < min_confidence:
        uncertain_triggers.append("low_confidence")
    if entropy_norm > max_entropy:
        uncertain_triggers.append("high_entropy")
    if margin < min_margin and top1_prob < 0.72:
        uncertain_triggers.append("low_margin")

    if uncertain_triggers:
        return OODDecision(
            status="uncertain",
            accepted=False,
            predicted_digit=None,
            confidence=round(top1_prob, 4),
            probabilities=[round(float(p), 4) for p in probs],
            message="Unclear or unfamiliar input. Please draw a clearer digit (0-9).",
            metrics={**metrics, "triggers": uncertain_triggers},
        )

    return OODDecision(
        status="accepted",
        accepted=True,
        predicted_digit=predicted_digit,
        confidence=round(top1_prob, 4),
        probabilities=[round(float(p), 4) for p in probs],
        message=f"Recognized digit {predicted_digit} with calibrated confidence.",
        metrics=metrics,
    )
