#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
SEG_DIR = ROOT / "data" / "segments"
WEIGHT_DIR = ROOT / "weights"
TRAIN_PLOT_DIR = ROOT / "plots" / "training"
CONF_PATH = ROOT / "plots" / "confusion_matrix.png"


def configure_seeds() -> None:
    os.environ["PYTHONHASHSEED"] = "42"
    np.random.seed(42)
    tf.random.set_seed(42)


def build_model() -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(180, 1)),
            keras.layers.Conv1D(8, 5, strides=1, padding="valid", activation="relu"),
            keras.layers.MaxPool1D(pool_size=2, strides=2),
            keras.layers.Conv1D(16, 5, strides=1, padding="valid", activation="relu"),
            keras.layers.MaxPool1D(pool_size=2, strides=2),
            keras.layers.Flatten(),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(4),
        ]
    )
    assert model.count_params() == 22372, f"Unexpected parameter count: {model.count_params()}"
    return model


def plot_history(history: keras.callbacks.History) -> None:
    TRAIN_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    hist = history.history
    epochs = np.arange(1, len(hist["loss"]) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, hist["accuracy"], label="Train accuracy")
    plt.plot(epochs, hist["val_accuracy"], label="Val accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(TRAIN_PLOT_DIR / "accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, hist["loss"], label="Train loss")
    plt.plot(epochs, hist["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(TRAIN_PLOT_DIR / "loss.png", dpi=150)
    plt.close()


def main() -> int:
    configure_seeds()
    required = [SEG_DIR / "X_train.npy", SEG_DIR / "y_train.npy", SEG_DIR / "X_val.npy", SEG_DIR / "y_val.npy", SEG_DIR / "X_test.npy", SEG_DIR / "y_test.npy"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset files:\n" + "\n".join(missing))

    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "plots").mkdir(parents=True, exist_ok=True)
    x_train = np.load(SEG_DIR / "X_train.npy").astype(np.float32) / 32768.0
    y_train = np.load(SEG_DIR / "y_train.npy")
    x_val = np.load(SEG_DIR / "X_val.npy").astype(np.float32) / 32768.0
    y_val = np.load(SEG_DIR / "y_val.npy")
    x_test = np.load(SEG_DIR / "X_test.npy").astype(np.float32) / 32768.0
    y_test = np.load(SEG_DIR / "y_test.npy")

    x_train = x_train[..., np.newaxis]
    x_val = x_val[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    callback = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True)
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), batch_size=64, epochs=50, callbacks=[callback], verbose=2)

    model.save(WEIGHT_DIR / "cnn_weights_float.h5")
    np.save(WEIGHT_DIR / "training_history.npy", history.history)
    plot_history(history)

    val_best = max(history.history["val_accuracy"])
    if val_best < 0.90:
        print(f"WARNING: validation accuracy only reached {val_best:.4f}")
    test_logits = model.predict(x_test, verbose=0)
    test_pred = np.argmax(test_logits, axis=1)
    test_acc = float(np.mean(test_pred == y_test))
    print(f"Test accuracy: {test_acc:.5f}")
    print(classification_report(y_test, test_pred, digits=5))

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2, 3])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["N", "AF", "PVC", "O"])
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title("Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(CONF_PATH, dpi=150)
    plt.close(fig)
    print("PASS: model training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
