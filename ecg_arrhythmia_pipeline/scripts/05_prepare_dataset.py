#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SEG_DIR = ROOT / "data" / "segments"
MITDB_RECORDS = [
    "100", "101", "103", "105", "106", "108", "109", "111", "112", "113",
    "114", "115", "116", "117", "118", "119", "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "217", "219", "220", "221", "222", "223", "228",
    "230", "231", "232", "233", "234",
]
AFDB_RECORDS = [
    "04015", "04043", "04048", "04126", "04746", "04908", "04936", "05091",
    "05121", "05261", "06426", "06453", "06995", "07162", "07859", "07879",
    "07910", "08215", "08219", "08378", "08405", "08434", "08455",
]
AAMI_MAP = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "V": 2, "E": 2,
    "A": 3, "a": 3, "J": 3, "S": 3, "F": 3, "f": 3, "/": 3, "Q": 3,
}


def load_script(name: str):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def normalize_window_q15(window: np.ndarray) -> np.ndarray:
    xmin = float(np.min(window))
    xmax = float(np.max(window))
    if xmax == xmin:
        return np.zeros_like(window, dtype=np.int16)
    xnorm = (window - xmin) / (xmax - xmin)
    return np.clip(np.round(xnorm * 32767), 0, 32767).astype(np.int16)


def match_label(peak: int, ann_samples: np.ndarray, ann_symbols: np.ndarray, tol: int = 10) -> int | None:
    if len(ann_samples) == 0:
        return None
    idx = int(np.argmin(np.abs(ann_samples - peak)))
    if abs(int(ann_samples[idx]) - int(peak)) > tol:
        return None
    return AAMI_MAP.get(str(ann_symbols[idx]))


def split_records(records: list[str], rng: np.random.Generator) -> tuple[list[str], list[str], list[str]]:
    shuffled = list(records)
    rng.shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(round(n_total * 0.70))
    n_val = int(round(n_total * 0.15))
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]
    return train, val, test


def collect_mitdb_records(records: list[str], fmod, pmod) -> list[tuple[np.ndarray, int]]:
    collected: list[tuple[np.ndarray, int]] = []
    for record in records:
        print(f"Processing MIT-BIH record {record}")
        rec = wfdb.rdrecord(str(RAW_DIR / "mitdb" / record))
        ann = wfdb.rdann(str(RAW_DIR / "mitdb" / record), "atr")
        filtered = fmod.apply_filter_chain(rec.p_signal[:, 0])
        peaks = pmod.pan_tompkins_detect(filtered)["peaks"]
        ann_samples = ann.sample
        ann_symbols = np.array(ann.symbol)
        for peak in peaks:
            if peak - 90 < 0 or peak + 90 > len(filtered):
                continue
            label = match_label(peak, ann_samples, ann_symbols, 10)
            if label is None:
                continue
            window = filtered[peak - 90:peak + 90]
            collected.append((normalize_window_q15(window), label))
    return collected


def collect_afdb_records(records: list[str], fmod, pmod) -> list[tuple[np.ndarray, int]]:
    collected: list[tuple[np.ndarray, int]] = []
    for record in records:
        print(f"Processing AFDB record {record}")
        rec = wfdb.rdrecord(str(RAW_DIR / "afdb" / record))
        try:
            beat_ann = wfdb.rdann(str(RAW_DIR / "afdb" / record), "qrs")
        except Exception:
            beat_ann = wfdb.rdann(str(RAW_DIR / "afdb" / record), "atr")
        filtered = fmod.apply_filter_chain(rec.p_signal[:, 0])
        peaks = pmod.pan_tompkins_detect(filtered)["peaks"]
        ann_samples = beat_ann.sample
        for peak in peaks:
            if peak - 90 < 0 or peak + 90 > len(filtered):
                continue
            if len(ann_samples) == 0:
                continue
            idx = int(np.argmin(np.abs(ann_samples - peak)))
            if abs(int(ann_samples[idx]) - int(peak)) > 10:
                continue
            window = filtered[peak - 90:peak + 90]
            collected.append((normalize_window_q15(window), 1))
    return collected


def to_arrays(records: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray]:
    if not records:
        return np.empty((0, 180), dtype=np.int16), np.empty((0,), dtype=np.int64)
    x = np.stack([item[0] for item in records]).astype(np.int16)
    y = np.array([item[1] for item in records], dtype=np.int64)
    return x, y


def augment_balance(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    class_counts = {cls: int(np.sum(y == cls)) for cls in range(4)}
    target = max(class_counts.values()) if class_counts else 0
    x_out = [x]
    y_out = [y]
    for cls in range(4):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) == 0:
            continue
        need = target - len(cls_idx)
        if need <= 0:
            continue
        chosen = rng.choice(cls_idx, size=need, replace=True)
        base = x[chosen].astype(np.float64) / 32767.0
        noisy = np.clip(base + rng.normal(0.0, 0.01, base.shape), 0.0, 1.0)
        x_out.append(np.round(noisy * 32767).astype(np.int16))
        y_out.append(np.full(need, cls, dtype=np.int64))
    return np.concatenate(x_out, axis=0), np.concatenate(y_out, axis=0)


def class_stats(y: np.ndarray) -> dict[int, int]:
    return {cls: int(np.sum(y == cls)) for cls in range(4)}


def print_stats(name: str, y: np.ndarray) -> None:
    stats = class_stats(y)
    print(f"{name}: N={stats[0]} AF={stats[1]} PVC={stats[2]} O={stats[3]} total={len(y)}")


def main() -> int:
    np.random.seed(42)
    rng = np.random.default_rng(42)
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    if not (RAW_DIR / "mitdb" / "100.hea").exists():
        raise FileNotFoundError("MIT-BIH data missing. Run scripts/01_download_data.py first.")
    fmod = load_script("02_design_filters.py")
    pmod = load_script("04_pan_tompkins.py")

    mit_train, mit_val, mit_test = split_records(MITDB_RECORDS, rng)
    af_train, af_val, af_test = split_records(AFDB_RECORDS, rng)

    train_records = collect_mitdb_records(mit_train, fmod, pmod) + collect_afdb_records(af_train, fmod, pmod)
    val_records = collect_mitdb_records(mit_val, fmod, pmod) + collect_afdb_records(af_val, fmod, pmod)
    test_records = collect_mitdb_records(mit_test, fmod, pmod) + collect_afdb_records(af_test, fmod, pmod)

    x_train, y_train = to_arrays(train_records)
    x_val, y_val = to_arrays(val_records)
    x_test, y_test = to_arrays(test_records)
    print("Class balance before augmentation")
    print_stats("Train", y_train)
    print_stats("Val", y_val)
    print_stats("Test", y_test)

    x_train_aug, y_train_aug = augment_balance(x_train, y_train, rng)
    shuffle = rng.permutation(len(y_train_aug))
    x_train_aug = x_train_aug[shuffle]
    y_train_aug = y_train_aug[shuffle]
    print("Class balance after augmentation")
    print_stats("TrainAug", y_train_aug)

    np.save(SEG_DIR / "X_train.npy", x_train_aug)
    np.save(SEG_DIR / "y_train.npy", y_train_aug)
    np.save(SEG_DIR / "X_val.npy", x_val)
    np.save(SEG_DIR / "y_val.npy", y_val)
    np.save(SEG_DIR / "X_test.npy", x_test)
    np.save(SEG_DIR / "y_test.npy", y_test)
    assert x_train_aug.shape[1] == 180 and x_val.shape[1] == 180 and x_test.shape[1] == 180
    print("PASS: dataset files saved to data/segments")
    return 0


if __name__ == "__main__":
    sys.exit(main())
