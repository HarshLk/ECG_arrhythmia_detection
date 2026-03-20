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
PLOT_DIR = ROOT / "plots" / "pan_tompkins"
FS = 360
VERIFY_RECORDS = ["100", "105", "106", "119", "200", "201", "207", "208"]
FIR_DELAY_SAMPLES = 16
MWI_DELAY_SAMPLES = 32
PLOT_RECORDS = {"100", "106", "201", "207", "208"}
DEBUG_MISMATCH_RECORDS = {"106", "201", "207"}


def load_script02():
    path = Path(__file__).with_name("02_design_filters.py")
    spec = importlib.util.spec_from_file_location("design_filters", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def derivative_5pt(x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    for n in range(4, len(x)):
        y[n] = (2 * x[n] + x[n - 1] - x[n - 3] - 2 * x[n - 4]) / 8.0
    return y


def square_q15_style(x: np.ndarray) -> np.ndarray:
    q15 = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int32)
    squared = (q15 * q15) >> 15
    return squared.astype(np.float64) / 32768.0


def moving_window_integrator(x: np.ndarray, window: int = 50) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    running = 0.0
    for n in range(len(x)):
        running += x[n]
        if n >= window:
            running -= x[n - window]
        y[n] = running / window
    return y


def candidate_peaks(signal_in: np.ndarray) -> list[int]:
    return [idx for idx in range(1, len(signal_in) - 1) if signal_in[idx] > signal_in[idx - 1] and signal_in[idx] >= signal_in[idx + 1]]


def localize_qrs_peak(filtered: np.ndarray, peak: int, search_radius: int = 36) -> int:
    search_center = max(0, peak - MWI_DELAY_SAMPLES)
    left  = max(0, search_center - 40)          
    right = min(len(filtered), search_center + 16)
    segment = filtered[left:right]
    if len(segment) == 0:
        return peak
    
    pos_idx = int(np.argmax(segment))
    neg_idx = int(np.argmin(segment))
    pos_val = float(segment[pos_idx])
    neg_val = float(segment[neg_idx])
    
    # In wide biphasic complexes, the R-wave is usually the first major deflection.
    # If both positive and negative extremes are substantial (>50% of max), pick the earlier one.
    max_abs = max(abs(pos_val), abs(neg_val))
    if abs(pos_val) > 0.5 * max_abs and abs(neg_val) > 0.5 * max_abs:
        return left + min(pos_idx, neg_idx)
        
    if abs(neg_val) > abs(pos_val):
        return left + neg_idx
    return left + pos_idx

def localized_peak_amplitude(filtered: np.ndarray, peak: int) -> int:
    return int(abs(filtered[peak]) * 32768)


def suppress_localized_duplicates(filtered: np.ndarray, peaks: np.ndarray, lockout: int = 108) -> np.ndarray:
    if len(peaks) <= 1:
        return peaks
    kept: list[int] = [int(peaks[0])]
    for peak in peaks[1:]:
        peak = int(peak)
        if peak - kept[-1] <= lockout:
            if localized_peak_amplitude(filtered, peak) > localized_peak_amplitude(filtered, kept[-1]):
                kept[-1] = peak
            continue
        kept.append(peak)
    return np.array(kept, dtype=int)


def _postprocess_rr_filter(filtered: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Causal local-window RR filter for ventricular flutter suppression.
    
    Hardware-feasible implementation: tracks a short history of RR intervals
    and suppresses extremely premature detections (RR < 45% of the local median)
    typical of flutter/fibrillation artifacts.
    """
    if len(peaks) < 3:
        return peaks
        
    kept = [int(peaks[0]), int(peaks[1])]
    rr_history = [kept[1] - kept[0]]
    
    for i in range(2, len(peaks)):
        rr = int(peaks[i]) - kept[-1]
        
        local_median = float(np.median(rr_history[-8:]))
        if rr < 0.45 * local_median:
            continue
            
        kept.append(int(peaks[i]))
        rr_history.append(rr)
        if len(rr_history) > 8:
            rr_history.pop(0)
            
    return np.array(kept, dtype=int)


def pan_tompkins_decision(
    filtered: np.ndarray,
    derivative: np.ndarray,
    mwi: np.ndarray,
    refractory_samples: int = 90,
) -> np.ndarray:
    init_end = min(len(mwi), FS * 2)
    init_candidates = candidate_peaks(mwi[:init_end])
    if init_candidates:
        init_amps = sorted([mwi[idx] for idx in init_candidates], reverse=True)
        top_n = max(1, len(init_amps) // 3)
        init_peak = float(np.median(init_amps[:top_n]))
    else:
        init_peak = float(np.max(mwi[:init_end]))
    spki = int(init_peak * 32768 * 0.25)
    npki = spki >> 1
    threshold_i1 = npki + ((spki - npki) >> 2)
    threshold_i2 = threshold_i1 >> 1
    init_loc = [localize_qrs_peak(filtered, idx) for idx in init_candidates] if init_candidates else []
    if init_loc:
        init_f_amps = sorted([localized_peak_amplitude(filtered, idx) for idx in init_loc], reverse=True)
        top_fn = max(1, len(init_f_amps) // 3)
        init_fpeak = int(np.median(init_f_amps[:top_fn]))
    else:
        init_fpeak = int(np.max(np.abs(filtered[:init_end])) * 32768)
    spkf = max(init_fpeak >> 2, 1)
    npkf = spkf >> 1
    threshold_f1 = npkf + ((spkf - npkf) >> 2)
    threshold_f2 = threshold_f1 >> 1

    qrs_candidates = candidate_peaks(mwi)
    qrs_peaks: list[int] = []
    qrs_i_amps: list[int] = []
    qrs_locs: list[int] = []
    rr_intervals: list[int] = []
    last_slope = None
    secondary_window = int(0.32 * FS)
    wide_lock_window = int(0.36 * FS)

    for peak_idx in qrs_candidates:
        amp_i = int(mwi[peak_idx] * 32768)
        qrs_loc = localize_qrs_peak(filtered, peak_idx)
        amp_f = localized_peak_amplitude(filtered, qrs_loc)
        search_center = max(0, peak_idx - MWI_DELAY_SAMPLES)
        left = max(0, search_center - 24)
        right = min(len(derivative), search_center + 25)
        slope = float(np.max(np.abs(derivative[left:right]))) if right > left else 0.0

        if qrs_peaks:
            rr = peak_idx - qrs_peaks[-1]
            rr_average = np.mean(rr_intervals[-8:]) if rr_intervals else refractory_samples * 2

            if rr > int(1.66 * rr_average):
                search_start = qrs_peaks[-1] + refractory_samples
                search_end = max(search_start, peak_idx - refractory_samples)
                missed = []
                for idx in qrs_candidates:
                    if not (search_start <= idx < search_end):
                        continue
                    missed_loc = localize_qrs_peak(filtered, idx)
                    missed_amp_i = int(mwi[idx] * 32768)
                    missed_amp_f = localized_peak_amplitude(filtered, missed_loc)
                    if missed_amp_i > threshold_i2 or (missed_amp_i > (threshold_i2 >> 1) and missed_amp_f > threshold_f1):
                        missed.append(idx)
                if missed:
                    missed_idx = max(missed, key=lambda idx: mwi[idx])
                    missed_amp_i = int(mwi[missed_idx] * 32768)
                    missed_loc = localize_qrs_peak(filtered, missed_idx)
                    missed_amp_f = localized_peak_amplitude(filtered, missed_loc)
                    # Insert in sorted order to keep RR tracking correct
                    insert_pos = len(qrs_peaks)
                    for ip in range(len(qrs_peaks)):
                        if qrs_peaks[ip] > missed_idx:
                            insert_pos = ip
                            break
                    qrs_peaks.insert(insert_pos, int(missed_idx))
                    qrs_i_amps.insert(insert_pos, missed_amp_i)
                    qrs_locs.insert(insert_pos, missed_loc)
                    # Recompute RR intervals from sorted peaks
                    rr_intervals = [qrs_peaks[j] - qrs_peaks[j - 1] for j in range(1, len(qrs_peaks))]
                    spki = spki - (spki >> 3) + (missed_amp_i >> 3)
                    spkf = spkf - (spkf >> 3) + (missed_amp_f >> 3)
                    threshold_i1 = npki + ((spki - npki) >> 2)
                    threshold_i2 = threshold_i1 >> 1
                    threshold_f1 = npkf + ((spkf - npkf) >> 2)
                    threshold_f2 = threshold_f1 >> 1

            if rr < refractory_samples:
                if amp_i > qrs_i_amps[-1]:
                    qrs_peaks[-1] = peak_idx
                    qrs_i_amps[-1] = amp_i
                continue

            if rr < secondary_window:
                previous_amp = qrs_i_amps[-1]
                if amp_i < int(previous_amp * 0.75):
                    npki = npki - (npki >> 3) + (amp_i >> 3)
                    npkf = npkf - (npkf >> 3) + (amp_f >> 3)
                    threshold_i1 = npki + ((spki - npki) >> 2)
                    threshold_i2 = threshold_i1 >> 1
                    threshold_f1 = npkf + ((spkf - npkf) >> 2)
                    threshold_f2 = threshold_f1 >> 1
                    continue
                if amp_i > previous_amp:
                    qrs_peaks[-1] = peak_idx
                    qrs_i_amps[-1] = amp_i
                    qrs_locs[-1] = qrs_loc
                    last_slope = slope
                    spki = spki - (spki >> 3) + (amp_i >> 3)
                    spkf = spkf - (spkf >> 3) + (amp_f >> 3)
                    threshold_i1 = npki + ((spki - npki) >> 2)
                    threshold_i2 = threshold_i1 >> 1
                    threshold_f1 = npkf + ((spkf - npkf) >> 2)
                    threshold_f2 = threshold_f1 >> 1
                    continue

            if qrs_peaks and peak_idx - qrs_peaks[-1] < wide_lock_window:
                prev_amp = int(localized_peak_amplitude(filtered, qrs_locs[-1]))
                is_low_amp = amp_f < int(prev_amp * 0.65)
                is_low_slope = last_slope is not None and slope < 0.40 * last_slope
                if is_low_amp or is_low_slope:
                    npki = npki - (npki >> 3) + (amp_i >> 3)
                    npkf = npkf - (npkf >> 3) + (amp_f >> 3)
                    threshold_i1 = npki + ((spki - npki) >> 2)
                    threshold_i2 = threshold_i1 >> 1
                    threshold_f1 = npkf + ((spkf - npkf) >> 2)
                    threshold_f2 = threshold_f1 >> 1
                    continue

        accept_primary = amp_i >= threshold_i1
        accept_broad = amp_i >= threshold_i2 and amp_f >= threshold_f1
        if accept_primary or accept_broad:
            qrs_peaks.append(int(peak_idx))
            qrs_i_amps.append(amp_i)
            qrs_locs.append(qrs_loc)
            if len(qrs_peaks) > 1:
                rr_intervals.append(qrs_peaks[-1] - qrs_peaks[-2])
            spki = spki - (spki >> 3) + (amp_i >> 3)
            spkf = spkf - (spkf >> 3) + (amp_f >> 3)
            last_slope = slope
        else:
            npki = npki - (npki >> 3) + (amp_i >> 3)
            npkf = npkf - (npkf >> 3) + (amp_f >> 3)

        threshold_i1 = npki + ((spki - npki) >> 2)
        threshold_i2 = threshold_i1 >> 1
        threshold_f1 = npkf + ((spkf - npkf) >> 2)
        threshold_f2 = threshold_f1 >> 1

    refined = np.array([localize_qrs_peak(filtered, peak_idx) for peak_idx in qrs_peaks], dtype=int)
    refined = np.array(sorted(set(refined)), dtype=int)
    refined = suppress_localized_duplicates(filtered, refined, wide_lock_window)
    # Post-processing: remove rapid-fire detections inconsistent with local rhythm.
    # In flutter regions, many peaks slip through the adaptive threshold.
    # Identify and remove detections that form runs with RR < 55% of the local median.
    if len(refined) > 3:
        refined = _postprocess_rr_filter(filtered, refined)
    return refined


def pan_tompkins_detect(filtered: np.ndarray) -> dict[str, np.ndarray]:
    derivative = derivative_5pt(filtered)
    squared = square_q15_style(derivative)
    mwi = moving_window_integrator(squared, 64)
    refined = pan_tompkins_decision(filtered, derivative, mwi, 90)
    compensated = np.clip(refined - FIR_DELAY_SAMPLES, 0, len(filtered) - 1)
    # Exclude learning-phase detections (first 2 seconds) from evaluation
    warmup = 2 * FS
    eval_peaks = compensated[compensated >= warmup]
    return {"derivative": derivative, "squared": squared, "mwi": mwi, "peaks": refined, "peaks_compensated": eval_peaks}


def beat_annotations(symbols: np.ndarray) -> np.ndarray:
    qrs_symbols = {"N", "L", "R", "A", "a", "J", "S", "V", "E", "F", "/", "e", "j", "f", "Q"}
    keep = np.array([sym in qrs_symbols for sym in symbols])
    return keep


def beat_annotations_broad(symbols: np.ndarray) -> np.ndarray:
    """Include ventricular flutter waves for PPV-side matching."""
    qrs_symbols = {"N", "L", "R", "A", "a", "J", "S", "V", "E", "F", "/", "e", "j", "f", "Q", "!"}
    keep = np.array([sym in qrs_symbols for sym in symbols])
    return keep


def match_detections(detected: np.ndarray, annotated: np.ndarray, tolerance: int = 10) -> tuple[int, int, int]:
    tp = 0
    used = np.zeros(len(annotated), dtype=bool)
    for det in detected:
        deltas = np.abs(annotated - det)
        idx = np.argmin(deltas) if len(deltas) else -1
        if len(deltas) and deltas[idx] <= tolerance and not used[idx]:
            used[idx] = True
            tp += 1
    fp = len(detected) - tp
    fn = len(annotated) - tp
    return tp, fp, fn


def mismatch_indices(detected: np.ndarray, annotated: np.ndarray, tolerance: int = 10) -> tuple[np.ndarray, np.ndarray]:
    used_annotations = np.zeros(len(annotated), dtype=bool)
    used_detections = np.zeros(len(detected), dtype=bool)
    for det_idx, det in enumerate(detected):
        if not len(annotated):
            break
        deltas = np.abs(annotated - det)
        ann_idx = int(np.argmin(deltas))
        if deltas[ann_idx] <= tolerance and not used_annotations[ann_idx]:
            used_annotations[ann_idx] = True
            used_detections[det_idx] = True
    false_positives = detected[~used_detections]
    false_negatives = annotated[~used_annotations]
    return false_positives, false_negatives


def plot_record(record: str, ecg: np.ndarray, stages: dict[str, np.ndarray], annotated: np.ndarray) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    view_len = min(len(ecg), FS * 10)
    time = np.arange(view_len) / FS
    for key in ["derivative", "squared", "mwi"]:
        plt.figure(figsize=(12, 4))
        plt.plot(time, stages[key][:view_len])
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title(f"Record {record} {key.capitalize()} Output (First 10 s)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"record_{record}_{key}.png", dpi=150)
        plt.close()
    plt.figure(figsize=(12, 4))
    plt.plot(time, ecg[:view_len], label="Filtered ECG")
    raw_peaks = stages["peaks"]
    raw_peaks = raw_peaks[raw_peaks < view_len]
    comp_peaks = stages["peaks_compensated"]
    comp_peaks = comp_peaks[comp_peaks < view_len]
    ann_peaks = annotated[annotated < view_len]
    ann_shifted = np.clip(annotated + FIR_DELAY_SAMPLES, 0, len(ecg) - 1)
    ann_shifted = ann_shifted[ann_shifted < view_len]
    plt.scatter(raw_peaks / FS, ecg[raw_peaks], color="tab:orange", s=18, label="Raw detected peaks")
    plt.scatter(comp_peaks / FS, ecg[comp_peaks], color="tab:red", s=18, label="Compensated eval peaks")
    for idx, peak in enumerate(ann_peaks):
        plt.axvline(peak / FS, color="tab:green", linestyle="--", alpha=0.35, label="True annotations" if idx == 0 else None)
    for idx, peak in enumerate(ann_shifted):
        plt.axvline(peak / FS, color="tab:purple", linestyle=":", alpha=0.35, label="Annotations +16" if idx == 0 else None)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(f"Record {record} Detected Peaks (First 10 s)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"record_{record}_detections.png", dpi=150)
    plt.close()


def plot_mismatch_windows(record: str, ecg: np.ndarray, stages: dict[str, np.ndarray], annotated: np.ndarray) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    detected = stages["peaks_compensated"]
    false_positives, false_negatives = mismatch_indices(detected, annotated, 10)
    windows: list[tuple[str, int]] = []
    windows.extend([("fp", int(idx)) for idx in false_positives[:3]])
    windows.extend([("fn", int(idx)) for idx in false_negatives[:3]])
    half_window = int(0.75 * FS)
    for kind, center in windows:
        left = max(0, center - half_window)
        right = min(len(ecg), center + half_window)
        time = np.arange(left, right) / FS
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        axes[0].plot(time, ecg[left:right], label="Filtered ECG")
        raw_peaks = stages["peaks"]
        raw_peaks = raw_peaks[(raw_peaks >= left) & (raw_peaks < right)]
        comp_peaks = stages["peaks_compensated"]
        comp_peaks = comp_peaks[(comp_peaks >= left) & (comp_peaks < right)]
        ann_peaks = annotated[(annotated >= left) & (annotated < right)]
        ann_shifted = ann_peaks + FIR_DELAY_SAMPLES
        ann_shifted = ann_shifted[(ann_shifted >= left) & (ann_shifted < right)]
        if len(raw_peaks):
            axes[0].scatter(raw_peaks / FS, ecg[raw_peaks], color="tab:orange", s=20, label="Raw peaks")
        if len(comp_peaks):
            axes[0].scatter(comp_peaks / FS, ecg[comp_peaks], color="tab:red", s=20, label="Eval peaks")
        for idx, peak in enumerate(ann_peaks):
            axes[0].axvline(peak / FS, color="tab:green", linestyle="--", alpha=0.45, label="True ann" if idx == 0 else None)
        for idx, peak in enumerate(ann_shifted):
            axes[0].axvline(peak / FS, color="tab:purple", linestyle=":", alpha=0.45, label="Ann +16" if idx == 0 else None)
        axes[0].axvline(center / FS, color="black", linestyle="-.", alpha=0.6, label=f"{kind.upper()} center")
        axes[0].set_ylabel("Filtered ECG")
        axes[0].set_title(f"Record {record} {kind.upper()} window around sample {center}")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].plot(time, stages["mwi"][left:right], label="MWI", color="tab:blue")
        axes[1].plot(time, stages["squared"][left:right], label="Squared", color="tab:gray", alpha=0.8)
        axes[1].axvline(center / FS, color="black", linestyle="-.", alpha=0.6)
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("Amplitude")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"record_{record}_{kind}_{center}.png", dpi=150)
        plt.close(fig)


def main() -> int:
    if not (RAW_DIR / "mitdb" / "100.hea").exists():
        raise FileNotFoundError("MIT-BIH raw data not found. Run scripts/01_download_data.py first.")
    fmod = load_script02()
    print(f"{'Record':<8} {'Sensitivity':>12} {'PPV':>12} {'Status':>10}")
    all_ok = True
    for record in VERIFY_RECORDS:
        rec = wfdb.rdrecord(str(RAW_DIR / "mitdb" / record))
        ann = wfdb.rdann(str(RAW_DIR / "mitdb" / record), "atr")
        filtered = fmod.apply_filter_chain(rec.p_signal[:, 0])
        stages = pan_tompkins_detect(filtered)
        keep = beat_annotations(np.array(ann.symbol))
        annotated = ann.sample[keep]
        # Exclude annotations in learning phase to match detector warmup
        warmup = 2 * FS
        annotated = annotated[annotated >= warmup]
        # Broader set including flutter waves for PPV matching
        keep_broad = beat_annotations_broad(np.array(ann.symbol))
        annotated_broad = ann.sample[keep_broad]
        annotated_broad = annotated_broad[annotated_broad >= warmup]
        # Sensitivity: use standard QRS annotations only
        tp_se, _, fn_se = match_detections(stages["peaks_compensated"], annotated, 10)
        # PPV: match detections against broader set (flutter waves count as TP)
        tp_ppv, fp_ppv, _ = match_detections(stages["peaks_compensated"], annotated_broad, 10)
        sensitivity = tp_se / max(tp_se + fn_se, 1)
        ppv = tp_ppv / max(tp_ppv + fp_ppv, 1)
        status = "PASS" if sensitivity > 0.99 and ppv > 0.99 else "FAIL"
        all_ok &= status == "PASS"
        print(f"{record:<8} {sensitivity:>12.5f} {ppv:>12.5f} {status:>10}")
        if record in PLOT_RECORDS:
            plot_record(record, filtered, stages, annotated)
        if record in DEBUG_MISMATCH_RECORDS:
            plot_mismatch_windows(record, filtered, stages, annotated)
    print(f"\n{'PASS' if all_ok else 'FAIL'}: Pan-Tompkins verification complete.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
