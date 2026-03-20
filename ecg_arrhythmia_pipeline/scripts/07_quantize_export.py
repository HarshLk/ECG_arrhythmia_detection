#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
SEG_DIR = ROOT / "data" / "segments"
WEIGHT_DIR = ROOT / "weights"


def load_train_module():
    path = Path(__file__).with_name("06_train_cnn.py")
    spec = importlib.util.spec_from_file_location("train_cnn", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def quantize_sym_int8(arr: np.ndarray) -> np.ndarray:
    max_abs = max(float(np.max(np.abs(arr))), 1e-8)
    scale = 127.0 / max_abs
    return np.clip(np.round(arr * scale), -128, 127).astype(np.int8)


def weight_hex(arr: np.ndarray) -> str:
    flat = arr.astype(np.int8).reshape(-1)
    return "\n".join(f"{(int(v) & 0xFF):02X}" for v in flat) + "\n"


def rep_dataset(x_train: np.ndarray):
    rng = np.random.default_rng(42)
    idx = rng.choice(len(x_train), size=min(200, len(x_train)), replace=False)
    for sample in x_train[idx]:
        yield [sample[np.newaxis, ..., np.newaxis].astype(np.float32)]


def evaluate_tflite(model_path: Path, x_test: np.ndarray, y_test: np.ndarray) -> float:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    scale, zero_point = input_details["quantization"]
    preds = []
    for sample in x_test:
        if scale > 0:
            quant = np.clip(np.round(sample / scale + zero_point), -128, 127).astype(np.int8)
        else:
            quant = sample.astype(np.int8)
        interpreter.set_tensor(input_details["index"], quant[np.newaxis, ..., np.newaxis])
        interpreter.invoke()
        logits = interpreter.get_tensor(output_details["index"])[0]
        preds.append(int(np.argmax(logits)))
    return float(np.mean(np.array(preds) == y_test))


def tensor_stats(name: str, arr: np.ndarray) -> None:
    flat = arr.reshape(-1)
    print(
        f"{name}: count={flat.size} min={int(flat.min())} max={int(flat.max())} "
        f"mean={float(np.mean(flat)):.4f} zero_pct={100*np.mean(flat==0):.2f}% "
        f"sat_pct={100*np.mean((flat==127)|(flat==-128)):.2f}%"
    )


def main() -> int:
    train_mod = load_train_module()
    required = [WEIGHT_DIR / "cnn_weights_float.h5", SEG_DIR / "X_train.npy", SEG_DIR / "X_test.npy", SEG_DIR / "y_test.npy"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    x_train = np.load(SEG_DIR / "X_train.npy").astype(np.float32) / 32768.0
    x_test = np.load(SEG_DIR / "X_test.npy").astype(np.float32) / 32768.0
    y_test = np.load(SEG_DIR / "y_test.npy")
    float_model = tf.keras.models.load_model(WEIGHT_DIR / "cnn_weights_float.h5")
    float_preds = np.argmax(float_model.predict(x_test[..., np.newaxis], verbose=0), axis=1)
    float_acc = float(np.mean(float_preds == y_test))

    converter = tf.lite.TFLiteConverter.from_keras_model(float_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: rep_dataset(x_train)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    tflite_path = WEIGHT_DIR / "cnn_weights_int8.tflite"
    tflite_path.write_bytes(tflite_model)

    quant_acc = evaluate_tflite(tflite_path, x_test, y_test)
    drop = float_acc - quant_acc
    print(f"Float accuracy:     {float_acc:.5f}")
    print(f"Quantized accuracy: {quant_acc:.5f}")
    print(f"{'PASS' if drop <= 0.02 else 'FAIL'}: accuracy degradation = {drop:.5f}")

    layers = [layer for layer in float_model.layers if layer.weights]
    export_order = []
    mem_files = ["conv1_weights.mem", "conv2_weights.mem", "fc1_weights.mem", "fc2_weights.mem"]
    assert len(layers) == 4, f"Expected 4 parameterized layers, found {len(layers)}"
    for layer, mem_name in zip(layers, mem_files):
        weights, biases = layer.get_weights()
        q_weights = quantize_sym_int8(weights)
        q_biases = quantize_sym_int8(biases)
        export_order.extend([q_weights.reshape(-1), q_biases.reshape(-1)])
        tensor_stats(layer.name, q_weights)
        (WEIGHT_DIR / mem_name).write_text(weight_hex(q_weights), encoding="ascii")

    coe_values = np.concatenate(export_order).astype(np.int8)
    assert coe_values.size == train_mod.build_model().count_params(), "COE entry count mismatch."
    coe_lines = [
        "memory_initialization_radix=16;",
        "memory_initialization_vector=",
        ",".join(f"{(int(v) & 0xFF):02X}" for v in coe_values) + ";",
    ]
    (WEIGHT_DIR / "cnn_weights.coe").write_text("\n".join(coe_lines) + "\n", encoding="ascii")
    print("PASS: INT8 exports written.")
    return 0 if drop <= 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
