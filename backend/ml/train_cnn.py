"""Train an improved TensorFlow/Keras CNN on MNIST with augmentation,
temperature-scaling calibration, Mahalanobis/energy OOD statistics,
and real evaluation artifact export.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Allow running both as module (`python -m backend.ml.train_cnn`) and script
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.ml.ood import (
    compute_cosine_similarities,
    compute_ece,
    compute_energy,
    compute_mahalanobis_distances,
    fit_temperature_scaling,
    softmax,
)

ML_DIR = Path(__file__).resolve().parent
MODEL_PATH = ML_DIR / "digitai_cnn.keras"
OOD_STATS_PATH = ML_DIR / "ood_stats.json"
ANALYTICS_PATH = ML_DIR / "analytics.json"


def build_cnn_model() -> keras.Model:
    """Build a 4-conv-layer VGG-style CNN with explicit penultimate and logits layers."""
    inputs = keras.Input(shape=(28, 28, 1), name="digit_input")

    # Block 1: fine stroke & edge filters
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv_1a")(inputs)
    x = layers.BatchNormalization(name="bn_1a")(x)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv_1b")(x)
    x = layers.BatchNormalization(name="bn_1b")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_1")(x)
    x = layers.Dropout(0.15, name="drop_1")(x)

    # Block 2: structural curve & loop filters (14x14 -> 7x7)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_2a")(x)
    x = layers.BatchNormalization(name="bn_2a")(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_2b")(x)
    x = layers.BatchNormalization(name="bn_2b")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_2")(x)
    x = layers.Dropout(0.25, name="drop_2")(x)

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="penultimate")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Dropout(0.35, name="drop_dense")(x)

    logits = layers.Dense(10, name="logits")(x)
    outputs = layers.Activation("softmax", name="digit_probs")(logits)

    model = keras.Model(inputs=inputs, outputs=outputs, name="digitai_mnist_cnn_v2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_stratified_split(
    x_data: np.ndarray,
    y_data: np.ndarray,
    val_per_class: int = 600,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split training data into disjoint train and validation sets with balanced classes."""
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []
    for c in range(10):
        idx = np.where(y_data == c)[0]
        rng.shuffle(idx)
        val_idx.append(idx[:val_per_class])
        train_idx.append(idx[val_per_class:])

    train_idx_arr = np.concatenate(train_idx)
    val_idx_arr = np.concatenate(val_idx)
    rng.shuffle(train_idx_arr)
    rng.shuffle(val_idx_arr)

    return (
        x_data[train_idx_arr],
        y_data[train_idx_arr],
        x_data[val_idx_arr],
        y_data[val_idx_arr],
    )


def make_augmented_dataset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int = 128,
) -> tf.data.Dataset:
    """Create tf.data pipeline with label-preserving geometric and stroke-width augmentation."""
    geom_aug = keras.Sequential(
        [
            layers.RandomRotation(0.04, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(0.10, fill_mode="constant", fill_value=0.0),
        ],
        name="digit_augmentation",
    )

    def augment_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        aug = geom_aug(images, training=True)

        # Stochastic stroke thickness variation (slight dilate or erode on subset of batch)
        batch_n = tf.shape(aug)[0]
        mode = tf.random.uniform([batch_n, 1, 1, 1], minval=0.0, maxval=1.0)
        dilated = tf.nn.max_pool2d(aug, ksize=2, strides=1, padding="SAME")
        eroded = -tf.nn.max_pool2d(-aug, ksize=2, strides=1, padding="SAME")

        aug = tf.where(mode < 0.16, dilated, aug)
        aug = tf.where((mode >= 0.16) & (mode < 0.30), eroded, aug)
        aug = tf.clip_by_value(aug, 0.0, 1.0)
        return aug, labels

    ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    ds = ds.shuffle(buffer_size=len(x_train), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> list[list[int]]:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix.tolist()


def compute_class_metrics(matrix: list[list[int]]) -> tuple[list[dict], float, float, float]:
    n = len(matrix)
    rows = []
    for i in range(n):
        tp = matrix[i][i]
        support = sum(matrix[i])
        pred_total = sum(matrix[r][i] for r in range(n))
        precision = tp / pred_total if pred_total > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        rows.append(
            {
                "digit": i,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": int(support),
            }
        )
    macro_precision = sum(r["precision"] for r in rows) / n
    macro_recall = sum(r["recall"] for r in rows) / n
    macro_f1 = sum(r["f1"] for r in rows) / n
    return rows, round(macro_precision, 4), round(macro_recall, 4), round(macro_f1, 4)


def compute_digit_heatmaps(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> list[list[list[float]]]:
    """Extract 14x14 mean conv_2b feature activations across correctly classified test digits."""
    conv2_layer = model.get_layer("conv_2b")
    activation_model = keras.Model(inputs=model.input, outputs=conv2_layer.output)

    heatmaps = []
    for digit in range(10):
        mask = (y_test == digit) & (y_pred == digit)
        samples = x_test[mask][:64]
        if len(samples) == 0:
            samples = x_test[y_test == digit][:16]

        feature_maps = activation_model.predict(samples, verbose=0)  # (N, 14, 14, 64)
        mean_map = np.mean(feature_maps, axis=(0, 3))  # (14, 14)
        max_val = float(np.max(mean_map))
        norm_map = mean_map / max_val if max_val > 0 else mean_map
        heatmaps.append([[round(float(v), 3) for v in row] for row in norm_map])

    return heatmaps


def fit_ood_statistics(
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> dict:
    """Fit temperature scaling and penultimate feature OOD parameters using train + val only."""
    probe_model = keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer("penultimate").output,
            model.get_layer("logits").output,
        ],
    )

    train_feats, _ = probe_model.predict(x_train, batch_size=256, verbose=0)
    val_feats, val_logits = probe_model.predict(x_val, batch_size=256, verbose=0)

    train_feats = train_feats.astype("float64")
    val_feats = val_feats.astype("float64")
    val_logits = val_logits.astype("float64")

    # 1. Temperature scaling fitted on validation logits
    temperature = fit_temperature_scaling(val_logits, y_val)

    # 2. Class centroids & regularized pooled covariance fitted on training features
    dim = train_feats.shape[1]
    class_means = np.zeros((10, dim), dtype="float64")
    centered_parts = []
    for c in range(10):
        c_feats = train_feats[y_train == c]
        class_means[c] = np.mean(c_feats, axis=0)
        centered_parts.append(c_feats - class_means[c])

    centered = np.vstack(centered_parts)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        cov = (centered.T @ centered) / float(len(centered))
    # Shrinkage regularization for numerical stability in 128D
    reg_cov = cov + 1e-2 * np.eye(dim, dtype="float64")
    precision_matrix = np.linalg.inv(reg_cov)

    centroid_norms = np.linalg.norm(class_means, axis=1, keepdims=True)
    norm_centroids = class_means / np.maximum(centroid_norms, 1e-8)

    # 3. Calibrate OOD thresholds on held-out validation digits (99th percentile in-dist)
    val_mahal = compute_mahalanobis_distances(val_feats, class_means, precision_matrix)
    val_cos = compute_cosine_similarities(val_feats, norm_centroids)
    val_energy = compute_energy(val_logits, temperature=temperature)

    thresholds = {
        "max_mahalanobis": round(float(np.percentile(val_mahal, 99.0)), 3),
        "min_cosine": round(float(max(0.45, np.percentile(val_cos, 1.0) - 0.06)), 4),
        "max_energy": round(float(np.percentile(val_energy, 99.0) + 1.5), 3),
        "min_confidence": 0.58,
        "max_entropy": 0.58,
        "min_margin": 0.22,
    }

    return {
        "temperature": temperature,
        "class_means": [[round(float(v), 6) for v in row] for row in class_means],
        "precision_matrix": [[round(float(v), 6) for v in row] for row in precision_matrix],
        "norm_centroids": [[round(float(v), 6) for v in row] for row in norm_centroids],
        "thresholds": thresholds,
        "val_percentiles": {
            "mahalanobis_p50": round(float(np.percentile(val_mahal, 50)), 3),
            "mahalanobis_p99": round(float(np.percentile(val_mahal, 99)), 3),
            "cosine_p01": round(float(np.percentile(val_cos, 1)), 4),
            "cosine_p50": round(float(np.percentile(val_cos, 50)), 4),
            "energy_p50": round(float(np.percentile(val_energy, 50)), 3),
            "energy_p99": round(float(np.percentile(val_energy, 99)), 3),
        },
    }


def train_and_export(epochs: int = 12, batch_size: int = 128) -> None:
    tf.keras.utils.set_random_seed(42)

    print("Loading MNIST dataset...")
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train_full = (x_train_full.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]

    x_train, y_train, x_val, y_val = build_stratified_split(x_train_full, y_train_full, val_per_class=600)
    print(f"Split sizes -> train: {len(x_train)}, val: {len(x_val)}, test: {len(x_test)}")

    train_ds = make_augmented_dataset(x_train, y_train, batch_size=batch_size)
    model = build_cnn_model()
    model.summary()

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"Training improved DigitAI CNN with augmentation (max {epochs} epochs)...")
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=2,
    )

    print("Fitting temperature calibration and feature-space OOD statistics...")
    ood_stats = fit_ood_statistics(model, x_train, y_train, x_val, y_val)
    print("Calibration & OOD thresholds:", ood_stats["thresholds"])
    print("Validation distribution:", ood_stats["val_percentiles"])

    # Untouched 10,000-sample test set evaluation
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    logit_model = keras.Model(inputs=model.input, outputs=model.get_layer("logits").output)
    test_logits = logit_model.predict(x_test, batch_size=256, verbose=0).astype("float64")

    raw_probs = softmax(test_logits, temperature=1.0)
    cal_probs = softmax(test_logits, temperature=ood_stats["temperature"])
    ece_before = compute_ece(raw_probs, y_test)
    ece_after = compute_ece(cal_probs, y_test)

    y_pred = np.argmax(cal_probs, axis=1)
    cm = compute_confusion_matrix(y_test, y_pred)
    class_metrics, macro_prec, macro_rec, macro_f1 = compute_class_metrics(cm)
    heatmaps = compute_digit_heatmaps(model, x_test, y_test, y_pred)

    print(
        f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f} | "
        f"Macro F1: {macro_f1:.4f} | ECE: {ece_before:.4f} -> {ece_after:.4f} (T={ood_stats['temperature']})"
    )

    history_rows = []
    train_accs = history.history["accuracy"]
    val_accs = history.history["val_accuracy"]
    train_losses = history.history["loss"]
    val_losses = history.history["val_loss"]

    for idx in range(len(train_accs)):
        history_rows.append(
            {
                "epoch": idx + 1,
                "train_acc": round(float(train_accs[idx]), 4),
                "val_acc": round(float(val_accs[idx]), 4),
                "train_loss": round(float(train_losses[idx]), 4),
                "val_loss": round(float(val_losses[idx]), 4),
            }
        )

    analytics_payload = {
        "summary": {
            "test_accuracy": round(float(test_acc), 4),
            "test_loss": round(float(test_loss), 4),
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "macro_f1": macro_f1,
            "ece": round(float(ece_after), 4),
            "ece_uncalibrated": round(float(ece_before), 4),
            "temperature": ood_stats["temperature"],
            "total_params": int(model.count_params()),
            "epochs_trained": len(history_rows),
            "test_samples": int(len(y_test)),
        },
        "history": history_rows,
        "confusion_matrix": cm,
        "class_metrics": class_metrics,
        "heatmaps": heatmaps,
        "ood_thresholds": ood_stats["thresholds"],
    }

    model.save(MODEL_PATH)
    OOD_STATS_PATH.write_text(json.dumps(ood_stats), encoding="utf-8")
    ANALYTICS_PATH.write_text(json.dumps(analytics_payload, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved OOD stats to {OOD_STATS_PATH}")
    print(f"Saved analytics to {ANALYTICS_PATH}")


if __name__ == "__main__":
    train_and_export()
