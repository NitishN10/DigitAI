"""Train a TensorFlow/Keras CNN on MNIST and export model + evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ML_DIR = Path(__file__).resolve().parent
MODEL_PATH = ML_DIR / "digitai_cnn.keras"
ANALYTICS_PATH = ML_DIR / "analytics.json"


def build_cnn_model() -> keras.Model:
    """Build a compact CNN tailored for 28x28 grayscale MNIST digits."""
    inputs = keras.Input(shape=(28, 28, 1), name="digit_input")
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv_1")(inputs)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_1")(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_2")(x)

    x = layers.Dropout(0.25, name="drop_conv")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.35, name="drop_dense")(x)
    outputs = layers.Dense(10, activation="softmax", name="digit_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="digitai_mnist_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> list[list[int]]:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix.tolist()


def compute_class_metrics(matrix: list[list[int]]) -> tuple[list[dict], float]:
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
    macro_f1 = sum(r["f1"] for r in rows) / n
    return rows, round(macro_f1, 4)


def compute_digit_heatmaps(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> list[list[list[float]]]:
    """Extract 14x14 mean convolutional feature activations for digits 0-9."""
    conv2_layer = model.get_layer("conv_2")
    activation_model = keras.Model(inputs=model.input, outputs=conv2_layer.output)

    heatmaps = []
    for digit in range(10):
        # Average conv_2 activations across up to 32 correctly predicted samples per digit
        mask = (y_test == digit) & (y_pred == digit)
        samples = x_test[mask][:32]
        if len(samples) == 0:
            samples = x_test[y_test == digit][:16]

        feature_maps = activation_model.predict(samples, verbose=0)  # (N, 14, 14, 64)
        mean_map = np.mean(feature_maps, axis=(0, 3))  # (14, 14)
        max_val = float(np.max(mean_map))
        norm_map = mean_map / max_val if max_val > 0 else mean_map
        heatmaps.append([[round(float(v), 3) for v in row] for row in norm_map])

    return heatmaps


def train_and_export(epochs: int = 8, batch_size: int = 128) -> None:
    tf.keras.utils.set_random_seed(42)

    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]

    model = build_cnn_model()
    model.summary()

    print(f"Training DigitAI CNN for {epochs} epochs...")
    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.1,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")

    probs = model.predict(x_test, batch_size=256, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    cm = compute_confusion_matrix(y_test, y_pred)
    class_metrics, macro_f1 = compute_class_metrics(cm)
    heatmaps = compute_digit_heatmaps(model, x_test, y_test, y_pred)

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
            "macro_f1": macro_f1,
            "total_params": int(model.count_params()),
            "epochs_trained": len(history_rows),
            "test_samples": int(len(y_test)),
        },
        "history": history_rows,
        "confusion_matrix": cm,
        "class_metrics": class_metrics,
        "heatmaps": heatmaps,
    }

    model.save(MODEL_PATH)
    ANALYTICS_PATH.write_text(json.dumps(analytics_payload, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved analytics to {ANALYTICS_PATH}")


if __name__ == "__main__":
    train_and_export()
