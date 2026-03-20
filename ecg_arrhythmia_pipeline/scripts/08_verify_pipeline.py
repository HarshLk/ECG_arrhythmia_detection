#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
SEG_DIR = ROOT / "data" / "segments"
MEM_DIR = ROOT / "data" / "mem_files"
WEIGHT_DIR = ROOT / "weights"


def load_script(name: str):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def synthetic_ecg(fs: int = 360, seconds: int = 5) -> np.ndarray:
    time = np.arange(fs * seconds) / fs
    ecg = 0.02 * np.sin(2 * np.pi * 0.5 * time)
    for center in [1.0, 2.0, 3.0, 4.0]:
        ecg += -0.1 * np.exp(-((time - (center - 0.03)) ** 2) / (2 * 0.008 ** 2))
        ecg += 0.8 * np.exp(-((time - center) ** 2) / (2 * 0.01 ** 2))
        ecg += -0.15 * np.exp(-((time - (center + 0.03)) ** 2) / (2 * 0.008 ** 2))
    ecg += 0.1 * np.sin(2 * np.pi * 50 * time)
    ecg += 0.2 * np.sin(2 * np.pi * 0.05 * time)
    return ecg


def parse_mem12(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="ascii").strip().splitlines()
    assert len(lines) == 1800, f"{path.name} line count mismatch"
    pattern = re.compile(r"^[0-9A-F]{3}$")
    for line in lines:
        assert pattern.match(line), f"{path.name} contains invalid hex line {line!r}"
    values = np.array([int(line, 16) for line in lines], dtype=np.uint16)
    assert np.all(values <= 4095), f"{path.name} has out-of-range samples"
    return values


def normalize_window_q15(window: np.ndarray) -> np.ndarray:
    xmin = int(window.min())
    xmax = int(window.max())
    if xmax == xmin:
        return np.zeros_like(window, dtype=np.int16)
    return np.round(((window - xmin) / (xmax - xmin)) * 32767).astype(np.int16)


def evaluate_tflite_batch(model_path: Path, samples: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    scale, zero_point = input_details["quantization"]
    preds = []
    for sample in samples.astype(np.float32) / 32768.0:
        quant = np.clip(np.round(sample / scale + zero_point), -128, 127).astype(np.int8)
        interpreter.set_tensor(input_details["index"], quant[np.newaxis, ..., np.newaxis])
        interpreter.invoke()
        logits = interpreter.get_tensor(output_details["index"])[0]
        preds.append(int(np.argmax(logits)))
    return np.array(preds, dtype=int)


def main() -> int:
    fmod = load_script("02_design_filters.py")
    pmod = load_script("04_pan_tompkins.py")
    tests: list[tuple[str, bool, str]] = []

    ecg = synthetic_ecg()
    float_out = fmod.apply_filter_chain(ecg)
    q15_in = fmod.q15_clip(ecg).astype(np.int16)
    q15_out = fmod.q15_to_float(fmod.apply_filter_chain_q15(q15_in))
    max_diff = float(np.max(np.abs(float_out - q15_out)))
    ok1 = max_diff < 0.01
    tests.append(("Filter chain consistency", ok1, f"max_diff={max_diff:.6f}"))

    peaks_float = pmod.pan_tompkins_detect(float_out)["peaks"]
    peaks_int = pmod.pan_tompkins_detect(q15_out)["peaks"]
    max_peak_delta = int(np.max(np.abs(peaks_float[: min(len(peaks_float), len(peaks_int))] - peaks_int[: min(len(peaks_float), len(peaks_int))]))) if len(peaks_float) and len(peaks_int) else 999
    ok2 = len(peaks_float) == len(peaks_int) and max_peak_delta <= 2
    tests.append(("Pan-Tompkins consistency", ok2, f"max_peak_delta={max_peak_delta}"))

    x_test_path = SEG_DIR / "X_test.npy"
    y_test_path = SEG_DIR / "y_test.npy"
    if x_test_path.exists() and y_test_path.exists():
        x_test = np.load(x_test_path)
        y_test = np.load(y_test_path)
        picks = []
        for cls, need in [(0, 4), (1, 2), (2, 2), (3, 2)]:
            idx = np.where(y_test == cls)[0][:need]
            picks.extend(idx.tolist())
        windows = x_test[picks]
        ok3 = windows.shape == (10, 180) and np.all((windows >= -32768) & (windows <= 32767))
        tests.append(("Beat window extraction", ok3, f"shape={windows.shape}"))
    else:
        windows = np.empty((0, 180), dtype=np.int16)
        tests.append(("Beat window extraction", False, "missing X_test.npy/y_test.npy"))

    if windows.shape[0] == 10 and (WEIGHT_DIR / "cnn_weights_float.h5").exists() and (WEIGHT_DIR / "cnn_weights_int8.tflite").exists():
        keras_model = tf.keras.models.load_model(WEIGHT_DIR / "cnn_weights_float.h5")
        float_preds = np.argmax(keras_model.predict(windows.astype(np.float32)[:, :, np.newaxis] / 32768.0, verbose=0), axis=1)
        tflite_preds = evaluate_tflite_batch(WEIGHT_DIR / "cnn_weights_int8.tflite", windows)
        matches = int(np.sum(float_preds == tflite_preds))
        ok4 = matches == 10
        tests.append(("CNN inference consistency", ok4, f"matches={matches}/10"))
    else:
        tests.append(("CNN inference consistency", False, "missing model files or samples"))

    mem_files = ["ecg_normal.mem", "ecg_af.mem", "ecg_pvc.mem", "ecg_other.mem"]
    mem_ok = True
    details = []
    for name in mem_files:
        path = MEM_DIR / name
        if not path.exists():
            mem_ok = False
            details.append(f"{name}=missing")
            continue
        parse_mem12(path)
        details.append(f"{name}=ok")
    coe_ok = False
    if (WEIGHT_DIR / "cnn_weights.coe").exists():
        content = (WEIGHT_DIR / "cnn_weights.coe").read_text(encoding="ascii")
        vector = content.split("=", 2)[-1].replace(";", "").replace("\n", "").replace(" ", "")
        entries = [item for item in vector.split(",") if item]
        coe_ok = len(entries) == 22372 and all(re.fullmatch(r"[0-9A-F]{2}", entry) for entry in entries)
    tests.append(("Hardware memory integrity", mem_ok and coe_ok, ", ".join(details) + f", coe_ok={coe_ok}"))

    sim_ok = False
    sim_detail = "missing mem/model files"
    if mem_ok and (WEIGHT_DIR / "cnn_weights_int8.tflite").exists():
        expected = {
            "ecg_normal.mem": 0,
            "ecg_af.mem": 1,
            "ecg_pvc.mem": 2,
            "ecg_other.mem": 3,
        }
        rows = []
        sim_ok = True
        for name, exp in expected.items():
            adc = parse_mem12(MEM_DIR / name)
            norm = (adc.astype(np.float64) - 2047.0) / 1228.0
            filtered = fmod.apply_filter_chain_q15(fmod.q15_clip(norm).astype(np.int16))
            peaks = pmod.pan_tompkins_detect(fmod.q15_to_float(filtered))["peaks"]
            windows_list = []
            for peak in peaks:
                if peak - 90 < 0 or peak + 90 > len(filtered):
                    continue
                windows_list.append(normalize_window_q15(filtered[peak - 90:peak + 90].astype(np.int32)))
            if not windows_list:
                sim_ok = False
                rows.append(f"{name}: no beats detected")
                continue
            preds = evaluate_tflite_batch(WEIGHT_DIR / "cnn_weights_int8.tflite", np.stack(windows_list))
            majority = Counter(preds.tolist()).most_common(1)[0][0]
            sim_ok &= majority == exp
            rows.append(f"{name}: counts={dict(Counter(preds.tolist()))}, expected={exp}, majority={majority}")
        sim_detail = " | ".join(rows)
    tests.append(("Full simulation", sim_ok, sim_detail))

    print(f"{'Test':<30} {'Status':<8} Details")
    all_pass = True
    for name, ok, detail in tests:
        all_pass &= ok
        print(f"{name:<30} {'PASS' if ok else 'FAIL':<8} {detail}")
    if all_pass:
        print("\nALL VERIFICATION TESTS PASSED — Hardware pipeline ready")
        return 0
    print("\nVerification failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
