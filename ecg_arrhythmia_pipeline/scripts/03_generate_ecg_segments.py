#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MEM_DIR = ROOT / "data" / "mem_files"
PLOT_DIR = ROOT / "plots" / "ecg_segments"
FILTER_PLOT_DIR = ROOT / "plots" / "filter_responses"
FS = 360
NORMAL_SYMBOLS = np.array(["N", "L", "R", "e", "j"])
OTHER_SYMBOLS = np.array(["A", "a", "J", "S", "F", "f", "/", "Q"])


def load_script02():
    path = Path(__file__).with_name("02_design_filters.py")
    spec = importlib.util.spec_from_file_location("design_filters", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    FILTER_PLOT_DIR.mkdir(parents=True, exist_ok=True)


def require_inputs() -> None:
    needed = [
        ROOT / "filter_coefficients" / "fir_lowpass_coeffs.mem",
        RAW_DIR / "mitdb" / "100.hea",
        RAW_DIR / "mitdb" / "108.hea",
        RAW_DIR / "mitdb" / "119.hea",
        RAW_DIR / "mitdb" / "207.hea",
        RAW_DIR / "afdb" / "04015.hea",
    ]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def load_record(db: str, record: str):
    base = RAW_DIR / db / record
    rec = wfdb.rdrecord(str(base))
    ann = wfdb.rdann(str(base), "atr")
    return rec, ann


def to_adc(signal_in: np.ndarray) -> np.ndarray:
    centered = signal_in - np.median(signal_in)
    peak = np.max(np.abs(centered))
    scale = 1.0 if peak == 0 else peak
    normalized = centered / scale
    adc = np.clip(np.round(normalized * 1228 + 2047), 0, 4095).astype(np.uint16)
    return adc


def adc_hex(values: np.ndarray) -> str:
    return "\n".join(f"{int(v):03X}" for v in values) + "\n"


def select_normal_segment() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec, ann = load_record("mitdb", "100")
    signal = rec.p_signal[:, 0]
    samples = ann.sample
    symbols = np.array(ann.symbol)
    normal_positions = samples[(np.isin(symbols, NORMAL_SYMBOLS)) & (samples > 1000)]
    assert len(normal_positions) > 0, "No qualifying normal beat found."
    for first_beat in normal_positions:
        start = int(first_beat - 90)
        end = start + 1800
        if start < 0 or end > len(signal):
            continue
        mask = (samples >= start) & (samples < end)
        local_samples = samples[mask]
        local_symbols = symbols[mask]
        if len(local_samples) < 5:
            continue
        if not np.all(np.isin(local_symbols, NORMAL_SYMBOLS)):
            continue
        rr = np.diff(local_samples)
        if len(rr) >= 2 and (np.std(rr) / max(np.mean(rr), 1.0)) > 0.20:
            continue
        return signal[start:end], local_samples - start, local_symbols
    raise RuntimeError("Unable to find pure normal segment with at least 5 consistent normal beats.")


def select_pvc_segment() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec, ann = load_record("mitdb", "119")
    signal = rec.p_signal[:, 0]
    samples = ann.sample
    symbols = np.array(ann.symbol)
    pvc_samples = samples[np.isin(symbols, ["V", "E"])]
    for pvc in pvc_samples:
        start = max(0, int(pvc - 540))
        end = start + 1800
        if end > len(signal):
            continue
        mask = (samples >= start) & (samples < end)
        local_symbols = symbols[mask]
        if np.sum(np.isin(local_symbols, ["V", "E"])) >= 3:
            return signal[start:end], samples[mask] - start, local_symbols
    raise RuntimeError("Unable to find PVC segment with at least 3 PVC beats.")


def select_other_segment() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    search_plan = [
        ("108", np.array(["/"])),
        ("207", OTHER_SYMBOLS),
    ]
    for record, target_symbols in search_plan:
        rec, ann = load_record("mitdb", record)
        signal = rec.p_signal[:, 0]
        samples = ann.sample
        symbols = np.array(ann.symbol)
        targets = samples[np.isin(symbols, target_symbols)]
        for sample in targets:
            start = max(0, int(sample - 300))
            end = start + 1800
            if end > len(signal):
                continue
            mask = (samples >= start) & (samples < end)
            local_samples = samples[mask]
            local_symbols = symbols[mask]
            if len(local_samples) < 3:
                continue
            if np.sum(np.isin(local_symbols, OTHER_SYMBOLS)) < 3:
                continue
            if not np.all(np.isin(local_symbols, OTHER_SYMBOLS)):
                continue
            return signal[start:end], local_samples - start, local_symbols
    raise RuntimeError("Unable to find Other-class segment.")


def select_af_segment() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec, ann = load_record("afdb", "04015")
    signal = rec.p_signal[:, 0]
    rhythm_marks = [(int(s), aux.strip()) for s, aux in zip(ann.sample, ann.aux_note)]
    af_start = None
    af_end = len(signal)
    for idx, (sample, aux) in enumerate(rhythm_marks):
        if "AFIB" in aux or "(AF" in aux:
            af_start = sample
            if idx + 1 < len(rhythm_marks):
                af_end = rhythm_marks[idx + 1][0]
            break
    assert af_start is not None, "No AF episode found in record 04015."
    end = min(af_start + 1800, af_end)
    if end - af_start < 1800:
        raise RuntimeError("AF episode shorter than 1800 samples.")
    segment = signal[af_start:af_start + 1800]
    beat_ann = wfdb.rdann(str(RAW_DIR / "afdb" / "04015"), "qrs")
    mask = (beat_ann.sample >= af_start) & (beat_ann.sample < af_start + 1800)
    symbols = np.array(["A"] * np.sum(mask))
    return segment, beat_ann.sample[mask] - af_start, symbols


def plot_segment(name: str, adc: np.ndarray, beat_locs: np.ndarray, beat_symbols: np.ndarray) -> None:
    time = np.arange(len(adc)) / FS
    plt.figure(figsize=(12, 4))
    plt.plot(time, adc, label=f"{name} segment")
    for idx, loc in enumerate(beat_locs):
        label = "Annotation" if idx == 0 else None
        plt.axvline(loc / FS, color="tab:red", linestyle="--", alpha=0.4, label=label)
        plt.text(loc / FS, int(adc[min(loc, len(adc) - 1)]) + 10, beat_symbols[idx], fontsize=8)
    plt.xlabel("Time (s)")
    plt.ylabel("ADC Count")
    plt.title(f"{name} ECG Segment with Beat Annotations")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"{name.lower()}_segment.png", dpi=150)
    plt.close()


def plot_filtered(name: str, adc: np.ndarray, filtered: np.ndarray) -> None:
    time = np.arange(len(adc)) / FS
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.plot(time, adc, label="ADC input")
    ax1.set_ylabel("ADC Count")
    ax1.set_title(f"{name} Segment Through Full Filter Chain")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(time, filtered, color="tab:orange", label="Filtered output")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Normalized")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(PLOT_DIR / f"{name.lower()}_filtered.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ensure_dirs()
    require_inputs()
    fmod = load_script02()

    selections = {
        "Normal": select_normal_segment(),
        "PVC": select_pvc_segment(),
        "AF": select_af_segment(),
        "Other": select_other_segment(),
    }
    mem_map = {
        "Normal": "ecg_normal.mem",
        "PVC": "ecg_pvc.mem",
        "AF": "ecg_af.mem",
        "Other": "ecg_other.mem",
    }

    for name, (segment, beat_locs, beat_symbols) in selections.items():
        adc = to_adc(segment)
        assert len(adc) == 1800, f"{name} segment length is not 1800."
        assert np.all((adc >= 0) & (adc <= 4095)), f"{name} ADC values out of range."
        assert len(beat_locs) >= 3, f"{name} segment has fewer than 3 annotations."
        plot_segment(name, adc, beat_locs.astype(int), beat_symbols)
        normalized = (adc.astype(np.float64) - 2047.0) / 1228.0
        filtered = fmod.apply_filter_chain(normalized)
        plot_filtered(name, adc, filtered)
        (MEM_DIR / mem_map[name]).write_text(adc_hex(adc), encoding="ascii")
        print(f"PASS: {name} segment exported to {mem_map[name]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
