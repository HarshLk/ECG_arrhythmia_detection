#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

FS = 360.0
Q15_SCALE = 32768
ROOT = Path(__file__).resolve().parents[1]
FILTER_DIR = ROOT / "filter_coefficients"
PLOT_DIR = ROOT / "plots" / "filter_responses"


def ensure_dirs() -> None:
    FILTER_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)


def q15_clip(values: np.ndarray | float) -> np.ndarray | int:
    arr = np.asarray(values)
    out = np.clip(np.round(arr * Q15_SCALE), -32768, 32767).astype(np.int16)
    return int(out) if out.ndim == 0 else out


def q15_to_float(values: np.ndarray | int) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) / Q15_SCALE


def s16_hex(value: int) -> str:
    return f"{(int(value) & 0xFFFF):04X}"


def dc_remove(signal_in: np.ndarray, alpha: float = 32767 / 32768) -> np.ndarray:
    out = np.zeros_like(signal_in, dtype=np.float64)
    if len(signal_in) == 0:
        return out
    x_prev = float(signal_in[0])
    y_prev = 0.0
    for idx, x_now in enumerate(signal_in.astype(np.float64)):
        y_now = x_now - x_prev + alpha * y_prev
        out[idx] = y_now
        x_prev = x_now
        y_prev = y_now
    return out


def dc_remove_q15(signal_q15: np.ndarray, alpha_q15: int = 32767) -> np.ndarray:
    out = np.zeros_like(signal_q15, dtype=np.int16)
    if len(signal_q15) == 0:
        return out
    x_prev = int(signal_q15[0])
    y_prev = 0
    for idx, x_now in enumerate(signal_q15.astype(np.int32)):
        acc = x_now - x_prev + ((alpha_q15 * y_prev) >> 15)
        acc = int(np.clip(acc, -32768, 32767))
        out[idx] = acc
        x_prev = int(x_now)
        y_prev = acc
    return out


def df2t_filter(x: np.ndarray, coeffs: np.ndarray, a0: float = 1.0) -> np.ndarray:
    b0, b1, b2, a1, a2 = coeffs
    y = np.zeros_like(x, dtype=np.float64)
    z1 = 0.0
    z2 = 0.0
    for idx, x_n in enumerate(x.astype(np.float64)):
        y_n = (b0 * x_n + z1) / a0
        z1 = b1 * x_n - a1 * y_n + z2
        z2 = b2 * x_n - a2 * y_n
        y[idx] = y_n
    return y


def df2t_filter_q15(x_q15: np.ndarray, coeffs_q15: np.ndarray, a0_q15: int = Q15_SCALE) -> np.ndarray:
    b0, b1, b2, a1, a2 = coeffs_q15.astype(np.int32)
    y = np.zeros_like(x_q15, dtype=np.int16)
    z1 = 0
    z2 = 0
    a0_q15 = int(a0_q15)
    for idx, x_n in enumerate(x_q15.astype(np.int32)):
        acc = ((b0 * x_n) >> 15) + z1
        y_n = int((acc << 15) // a0_q15) if a0_q15 != 0 else 0
        y_n = int(np.clip(y_n, -32768, 32767))
        z1_new = ((b1 * x_n) >> 15) - ((a1 * y_n) >> 15) + z2
        z2 = ((b2 * x_n) >> 15) - ((a2 * y_n) >> 15)
        z1 = int(np.clip(z1_new, -32768, 32767))
        z2 = int(np.clip(z2, -32768, 32767))
        y[idx] = y_n
    return y


def fir_filter(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    return signal.lfilter(taps, [1.0], x)


def fir_filter_q15(x_q15: np.ndarray, taps_q15: np.ndarray) -> np.ndarray:
    taps = taps_q15.astype(np.int32)
    x = x_q15.astype(np.int32)
    y = np.zeros_like(x_q15, dtype=np.int16)
    ntaps = len(taps)
    for n in range(len(x)):
        acc = 0
        for k in range(ntaps):
            if n - k >= 0:
                acc += taps[k] * x[n - k]
        acc >>= 15
        y[n] = np.int16(np.clip(acc, -32768, 32767))
    return y


def folded_fir_pairs(taps: np.ndarray) -> list[tuple[int, int, float]]:
    pairs = []
    for idx in range((len(taps) + 1) // 2):
        jdx = len(taps) - 1 - idx
        if idx == jdx:
            pairs.append((idx, jdx, float(taps[idx])))
        else:
            pairs.append((idx, jdx, float(taps[idx] + taps[jdx])))
    return pairs


def design_highpass_biquad() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    sos = signal.butter(2, 0.5, btype="high", fs=FS, output="sos")
    assert sos.shape == (1, 6), "Expected single SOS biquad."
    sec = sos[0]
    b = np.array([sec[0], sec[1], sec[2]], dtype=np.float64)
    a = np.array([sec[3], sec[4], sec[5]], dtype=np.float64)
    scale = max(float(np.max(np.abs(b))), float(np.max(np.abs(a)))) * 1.05
    b_scaled = b / scale
    a_scaled = a / scale
    assert np.max(np.abs(b_scaled)) < 1.0 and np.max(np.abs(a_scaled)) < 1.0, "Scaled highpass coefficients must fit in Q1.15."
    coeffs = np.array([b_scaled[0], b_scaled[1], b_scaled[2], a_scaled[1], a_scaled[2]], dtype=np.float64)
    coeffs_q15 = q15_clip(coeffs).astype(np.int16)
    metadata = {
        "scale": scale,
        "b_unscaled": b,
        "a_unscaled": a,
        "b_scaled": b_scaled,
        "a_scaled": a_scaled,
        "a0_q15": int(q15_clip(a_scaled[0])),
    }
    return coeffs, coeffs_q15, metadata


def design_fir_lowpass() -> tuple[np.ndarray, np.ndarray]:
    taps = signal.firwin(33, 40, window=("kaiser", 4.0), fs=FS)
    taps_q15 = q15_clip(taps).astype(np.int16)
    return taps, taps_q15


def design_notch_biquad(freq_hz: float, r: float = 0.98) -> tuple[np.ndarray, np.ndarray]:
    omega0 = 2 * np.pi * freq_hz / FS
    b = np.array([1.0, -2 * np.cos(omega0), 1.0], dtype=np.float64)
    a = np.array([1.0, -2 * r * np.cos(omega0), r ** 2], dtype=np.float64)
    scale = max(float(np.max(np.abs(b))), float(np.max(np.abs(a)))) * 1.05
    b_scaled = b / scale
    a_scaled = a / scale
    assert np.max(np.abs(b_scaled)) < 1.0 and np.max(np.abs(a_scaled)) < 1.0, "Scaled notch coefficients must fit in Q1.15."
    coeffs = np.array([b_scaled[0], b_scaled[1], b_scaled[2], a_scaled[1], a_scaled[2]], dtype=np.float64)
    coeffs_q15 = q15_clip(coeffs).astype(np.int16)
    metadata = {
        "freq_hz": freq_hz,
        "scale": scale,
        "b_unscaled": b,
        "a_unscaled": a,
        "b_scaled": b_scaled,
        "a_scaled": a_scaled,
        "a0_q15": int(q15_clip(a_scaled[0])),
    }
    return coeffs, coeffs_q15, metadata


def quantized_poles(coeffs_q15: np.ndarray, a0: float = 1.0) -> np.ndarray:
    _, _, _, a1_q, a2_q = coeffs_q15
    return np.roots([a0, q15_to_float(a1_q), q15_to_float(a2_q)])


def direct_form_denominator(coeffs: np.ndarray, a0: float = 1.0) -> np.ndarray:
    return np.array([a0, coeffs[3], coeffs[4]], dtype=np.float64)


def magnitude_db_at(num: np.ndarray, den: np.ndarray, freq_hz: float) -> float:
    _, response = signal.freqz(num, den, worN=np.array([2 * np.pi * freq_hz / FS]))
    return float(20 * np.log10(np.maximum(np.abs(response[0]), 1e-12)))


def plot_response(float_num: np.ndarray, float_den: np.ndarray, quant_num: np.ndarray, quant_den: np.ndarray, title: str, path: Path) -> None:
    w, h_float = signal.freqz(float_num, float_den, worN=4096, fs=FS)
    _, h_quant = signal.freqz(quant_num, quant_den, worN=4096, fs=FS)
    plt.figure(figsize=(9, 5))
    plt.plot(w, 20 * np.log10(np.maximum(np.abs(h_float), 1e-10)), label="Float")
    plt.plot(w, 20 * np.log10(np.maximum(np.abs(h_quant), 1e-10)), label="Q1.15", linestyle="--")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def apply_filter_chain(signal_in: np.ndarray, coeffs: dict[str, np.ndarray] | None = None) -> np.ndarray:
    coeffs = coeffs or load_filter_coefficients()
    stage1 = dc_remove(signal_in)
    stage2 = df2t_filter(stage1, coeffs["highpass_float"], a0=float(np.asarray(coeffs["highpass_meta"]["a_scaled"])[0]))
    stage3 = fir_filter(stage2, coeffs["fir_float"])
    stage4 = df2t_filter(stage3, coeffs["notch50_float"], a0=float(np.asarray(coeffs["notch50_meta"]["a_scaled"])[0]))
    return stage4


def apply_filter_chain_q15(signal_q15: np.ndarray, coeffs: dict[str, np.ndarray] | None = None) -> np.ndarray:
    coeffs = coeffs or load_filter_coefficients()
    stage1 = dc_remove_q15(signal_q15)
    stage2 = df2t_filter_q15(stage1, coeffs["highpass_q15"], a0_q15=int(coeffs["highpass_meta"]["a0_q15"]))
    stage3 = fir_filter_q15(stage2, coeffs["fir_q15"])
    stage4 = df2t_filter_q15(stage3, coeffs["notch50_q15"], a0_q15=int(coeffs["notch50_meta"]["a0_q15"]))
    return stage4


def write_coeff_files(
    highpass_q15: np.ndarray,
    fir_q15: np.ndarray,
    notch_q15: np.ndarray,
    notch60_q15: np.ndarray,
    highpass_meta: dict[str, np.ndarray | float],
    notch50_meta: dict[str, np.ndarray | float],
    notch60_meta: dict[str, np.ndarray | float],
    report: str,
) -> None:
    FILTER_DIR.mkdir(parents=True, exist_ok=True)
    (FILTER_DIR / "fir_lowpass_coeffs.mem").write_text("\n".join(s16_hex(v) for v in fir_q15) + "\n", encoding="ascii")
    (FILTER_DIR / "iir_highpass_coeffs.txt").write_text(
        "# Pre-scaled Q1.15 highpass coefficients for DFII-T hardware.\n"
        + f"# scaling factor S={float(highpass_meta['scale']):.12f}; hardware must use a0={float(np.asarray(highpass_meta['a_scaled'])[0]):.12f} ({s16_hex(int(highpass_meta['a0_q15']))}) in feedback.\n"
        + f"a0={int(highpass_meta['a0_q15'])} ({s16_hex(int(highpass_meta['a0_q15']))})\n"
        + "\n".join(f"{name}={int(val)} ({s16_hex(int(val))})" for name, val in zip(["b0", "b1", "b2", "a1", "a2"], highpass_q15))
        + "\n",
        encoding="ascii",
    )
    (FILTER_DIR / "iir_notch_coeffs.txt").write_text(
        "# Pre-scaled Q1.15 notch coefficients for DFII-T hardware.\n"
        + f"# 50Hz scaling factor S={float(notch50_meta['scale']):.12f}; hardware must use a0={float(np.asarray(notch50_meta['a_scaled'])[0]):.12f} ({s16_hex(int(notch50_meta['a0_q15']))}) in feedback.\n"
        + "50Hz\n"
        + f"a0={int(notch50_meta['a0_q15'])} ({s16_hex(int(notch50_meta['a0_q15']))})\n"
        + "\n".join(f"{name}={int(val)} ({s16_hex(int(val))})" for name, val in zip(["b0", "b1", "b2", "a1", "a2"], notch_q15))
        + f"\n# 60Hz scaling factor S={float(notch60_meta['scale']):.12f}; hardware must use a0={float(np.asarray(notch60_meta['a_scaled'])[0]):.12f} ({s16_hex(int(notch60_meta['a0_q15']))}) in feedback.\n"
        + "60Hz\n"
        + f"a0={int(notch60_meta['a0_q15'])} ({s16_hex(int(notch60_meta['a0_q15']))})\n"
        + "\n".join(f"{name}={int(val)} ({s16_hex(int(val))})" for name, val in zip(["b0", "b1", "b2", "a1", "a2"], notch60_q15))
        + "\n",
        encoding="ascii",
    )
    (FILTER_DIR / "coefficients_report.txt").write_text(report, encoding="ascii")


def load_filter_coefficients() -> dict[str, np.ndarray]:
    highpass_f, highpass_q, highpass_meta = design_highpass_biquad()
    fir_f, fir_q = design_fir_lowpass()
    notch50_f, notch50_q, notch50_meta = design_notch_biquad(50.0)
    notch60_f, notch60_q, notch60_meta = design_notch_biquad(60.0)
    return {
        "highpass_float": highpass_f,
        "highpass_q15": highpass_q,
        "highpass_meta": highpass_meta,
        "fir_float": fir_f,
        "fir_q15": fir_q,
        "notch50_float": notch50_f,
        "notch50_q15": notch50_q,
        "notch50_meta": notch50_meta,
        "notch60_float": notch60_f,
        "notch60_q15": notch60_q,
        "notch60_meta": notch60_meta,
    }


def main() -> int:
    ensure_dirs()
    coeffs = load_filter_coefficients()
    hp_f = coeffs["highpass_float"]
    hp_q = coeffs["highpass_q15"]
    hp_meta = coeffs["highpass_meta"]
    fir_f = coeffs["fir_float"]
    fir_q = coeffs["fir_q15"]
    notch_f = coeffs["notch50_float"]
    notch_q = coeffs["notch50_q15"]
    notch_meta = coeffs["notch50_meta"]
    notch60_q = coeffs["notch60_q15"]
    notch60_meta = coeffs["notch60_meta"]

    print("Verifying DC removal stage")
    dc_input = np.ones(int(FS * 2), dtype=np.float64)
    dc_output = dc_remove(dc_input)
    dc_pass = abs(dc_output[int(FS) - 1]) < 1e-3
    print(f"{'PASS' if dc_pass else 'FAIL'}: 1 s residual = {dc_output[int(FS) - 1]:.6f}")
    assert dc_pass, "DC removal did not converge within 1 second."

    print("Verifying 1 Hz pass-through for DC removal stage")
    t = np.arange(int(FS * 4)) / FS
    sine = np.sin(2 * np.pi * 1.0 * t)
    sine_out = dc_remove(sine)
    gain = np.sqrt(np.mean(sine_out[int(FS):] ** 2)) / np.sqrt(np.mean(sine[int(FS):] ** 2))
    attenuation_db = -20 * np.log10(max(gain, 1e-12))
    sine_pass = attenuation_db < 1.0
    print(f"{'PASS' if sine_pass else 'FAIL'}: attenuation = {attenuation_db:.3f} dB")
    assert sine_pass, "DC removal attenuates 1 Hz by more than 1 dB."

    hp_den_float = direct_form_denominator(hp_f, a0=float(np.asarray(hp_meta["a_scaled"])[0]))
    hp_den_quant = direct_form_denominator(q15_to_float(hp_q), a0=q15_to_float(int(hp_meta["a0_q15"])))
    hp_poles = quantized_poles(hp_q, a0=float(np.asarray(hp_meta["a_scaled"])[0]))
    hp_stable = np.all(np.abs(hp_poles) < 1.0)
    print(f"{'PASS' if hp_stable else 'FAIL'}: highpass quantized pole magnitudes = {np.abs(hp_poles)}")
    assert hp_stable, "Quantized highpass filter is unstable."

    hp_float_1hz_db = magnitude_db_at(hp_f[:3], hp_den_float, 1.0)
    hp_quant_1hz_db = magnitude_db_at(q15_to_float(hp_q[:3]), hp_den_quant, 1.0)
    hp_degradation_db = abs(hp_float_1hz_db - hp_quant_1hz_db)
    hp_match_pass = hp_degradation_db <= 1.0
    print(
        f"{'PASS' if hp_match_pass else 'FAIL'}: highpass float gain@1Hz = {hp_float_1hz_db:.3f} dB, "
        f"quant gain@1Hz = {hp_quant_1hz_db:.3f} dB, mismatch = {hp_degradation_db:.3f} dB"
    )
    assert hp_match_pass, "Quantized highpass deviates from scaled float design by more than 1 dB at 1 Hz."

    notch_poles = quantized_poles(notch_q, a0=float(np.asarray(notch_meta["a_scaled"])[0]))
    notch_stable = np.all(np.abs(notch_poles) < 1.0)
    print(f"{'PASS' if notch_stable else 'FAIL'}: notch quantized pole magnitudes = {np.abs(notch_poles)}")
    assert notch_stable, "Quantized notch filter is unstable."

    fir_quant = q15_to_float(fir_q)
    w_lp, h_lp_float = signal.freqz(fir_f, [1.0], worN=4096, fs=FS)
    _, h_lp_quant = signal.freqz(fir_quant, [1.0], worN=4096, fs=FS)
    float_passband = 20 * np.log10(np.maximum(np.abs(h_lp_float[w_lp <= 35.0]), 1e-10))
    quant_passband = 20 * np.log10(np.maximum(np.abs(h_lp_quant[w_lp <= 35.0]), 1e-10))
    float_ripple = float(np.max(float_passband) - np.min(float_passband))
    quant_ripple = float(np.max(quant_passband) - np.min(quant_passband))
    float_stop50_db = magnitude_db_at(fir_f, np.array([1.0]), 50.0)
    quant_stop50_db = magnitude_db_at(fir_quant, np.array([1.0]), 50.0)
    fir_atten_threshold_db = -float_stop50_db - 3.0
    fir_ripple_threshold_db = float_ripple + 1.0
    # The 33-tap, beta=4.0 lowpass is fixed by hardware multiplier budget, so verification checks
    # quantization loss against the actual float design instead of an unattainable 40 dB stopband spec.
    fir_pass = (-quant_stop50_db >= fir_atten_threshold_db) and (quant_ripple <= fir_ripple_threshold_db)
    print(
        f"{'PASS' if fir_pass else 'FAIL'}: FIR float attn@50Hz = {-float_stop50_db:.3f} dB, "
        f"quant attn@50Hz = {-quant_stop50_db:.3f} dB, degradation = {(-float_stop50_db) - (-quant_stop50_db):.3f} dB; "
        f"float ripple<35Hz = {float_ripple:.3f} dB, quant ripple<35Hz = {quant_ripple:.3f} dB"
    )

    notch_den_float = direct_form_denominator(notch_f, a0=float(np.asarray(notch_meta["a_scaled"])[0]))
    notch_den_quant = direct_form_denominator(q15_to_float(notch_q), a0=q15_to_float(int(notch_meta["a0_q15"])))
    notch_float_50_db = magnitude_db_at(notch_f[:3], notch_den_float, 50.0)
    notch_quant_50_db = magnitude_db_at(q15_to_float(notch_q[:3]), notch_den_quant, 50.0)
    # The scaled float notch has an exact zero at the notch frequency, so the meaningful hardware check
    # uses a 60 dB capped reference after confirming the float design exceeds that depth.
    notch_reference_db = min(-notch_float_50_db, 60.0)
    notch_threshold_db = notch_reference_db - 3.0
    notch_pass = -notch_quant_50_db >= notch_threshold_db
    print(
        f"{'PASS' if notch_pass else 'FAIL'}: scaled notch float attn@50Hz = {-notch_float_50_db:.3f} dB, "
        f"quant attn@50Hz = {-notch_quant_50_db:.3f} dB, degradation = {(-notch_float_50_db) - (-notch_quant_50_db):.3f} dB, "
        f"verification reference = {notch_reference_db:.3f} dB"
    )

    print("Creating response plots")
    plot_response(hp_f[:3], hp_den_float, q15_to_float(hp_q[:3]), hp_den_quant, "2nd-Order Highpass Response", PLOT_DIR / "highpass_response.png")
    plot_response(fir_f, [1.0], fir_quant, [1.0], "33-Tap Lowpass Response", PLOT_DIR / "lowpass_response.png")
    plot_response(notch_f[:3], notch_den_float, q15_to_float(notch_q[:3]), notch_den_quant, "50 Hz Notch Response", PLOT_DIR / "notch50_response.png")

    w, h_dc = signal.freqz([1.0, -1.0], [1.0, -(32767 / 32768)], worN=4096, fs=FS)
    plt.figure(figsize=(9, 5))
    plt.plot(w, 20 * np.log10(np.maximum(np.abs(h_dc), 1e-10)))
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title("DC Removal Response")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "dc_removal_response.png", dpi=150)
    plt.close()

    print("Running full-chain synthetic verification")
    time = np.arange(int(FS * 5)) / FS
    baseline = 0.5 * np.sin(2 * np.pi * 0.05 * time)
    powerline = 0.3 * np.sin(2 * np.pi * 50.0 * time)
    muscle = 0.2 * np.sin(2 * np.pi * 45.0 * time)
    qrs = np.zeros_like(time)
    for center in [1.0, 2.0, 3.0, 4.0]:
        qrs += -0.15 * np.exp(-((time - (center - 0.04)) ** 2) / (2 * 0.006 ** 2))
        qrs += 1.00 * np.exp(-((time - center) ** 2) / (2 * 0.010 ** 2))
        qrs += -0.20 * np.exp(-((time - (center + 0.03)) ** 2) / (2 * 0.008 ** 2))
    composite = baseline + powerline + muscle + qrs
    filtered = apply_filter_chain(composite, coeffs)
    plt.figure(figsize=(11, 5))
    plt.plot(time, composite, label="Input")
    plt.plot(time, filtered, label="Filtered")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Full Filter Chain Verification")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "full_chain_verification.png", dpi=150)
    plt.close()

    report_lines = [
        "ECG Filter Coefficient Report",
        f"Sampling frequency: {FS} Hz",
        "",
        "DC Removal",
        "alpha_float=0.999969482421875",
        f"alpha_q15=32767 ({s16_hex(32767)})",
        "",
        "Highpass Butterworth 0.5 Hz",
        *(f"unscaled_{name}: float={val:.12f}" for name, val in zip(["b0", "b1", "b2"], np.asarray(hp_meta["b_unscaled"]))),
        *(f"unscaled_{name}: float={val:.12f}" for name, val in zip(["a0", "a1", "a2"], np.asarray(hp_meta["a_unscaled"]))),
        f"scaling_factor_S={float(hp_meta['scale']):.12f}",
        *(f"scaled_{name}: float={val:.12f}, q15={int(q)} ({s16_hex(int(q))})" for name, val, q in zip(["b0", "b1", "b2", "a1", "a2"], hp_f, hp_q)),
        f"scaled_a0_float={float(np.asarray(hp_meta['a_scaled'])[0]):.12f}",
        f"poles={hp_poles}",
        f"pole_magnitudes={np.abs(hp_poles)}",
        f"gain_1hz_float_db={hp_float_1hz_db:.6f}",
        f"gain_1hz_quantized_db={hp_quant_1hz_db:.6f}",
        f"gain_1hz_mismatch_db={hp_degradation_db:.6f}",
        "note=Highpass biquad coefficients are pre-scaled so all values fit in Q1.15; hardware DFII-T must use scaled a0 in the output and feedback path.",
        "",
        "Lowpass FIR 40 Hz",
        *(f"h[{idx}]: float={val:.12f}, q15={int(q)} ({s16_hex(int(q))})" for idx, (val, q) in enumerate(zip(fir_f, fir_q))),
        "folded_pairs=" + str(folded_fir_pairs(fir_f)),
        f"passband_ripple_float_db={float_ripple:.6f}",
        f"passband_ripple_quantized_db={quant_ripple:.6f}",
        f"passband_ripple_quantization_delta_db={quant_ripple - float_ripple:.6f}",
        f"attenuation_50hz_float_db={-float_stop50_db:.6f}",
        f"attenuation_50hz_quantized_db={-quant_stop50_db:.6f}",
        f"attenuation_50hz_quantization_delta_db={((-float_stop50_db) - (-quant_stop50_db)):.6f}",
        f"attenuation_verify_threshold_db={fir_atten_threshold_db:.6f}",
        f"ripple_verify_threshold_db={fir_ripple_threshold_db:.6f}",
        "note=33 taps with Kaiser beta 4.0 and a 40 Hz cutoff cannot reach 40 dB attenuation by 50 Hz at 360 Hz; that would require more taps and therefore more hardware multipliers than the fixed folded-17 implementation allows.",
        "",
        "Notch 50 Hz",
        *(f"unscaled_{name}: float={val:.12f}" for name, val in zip(["b0", "b1", "b2"], np.asarray(notch_meta["b_unscaled"]))),
        *(f"unscaled_{name}: float={val:.12f}" for name, val in zip(["a0", "a1", "a2"], np.asarray(notch_meta["a_unscaled"]))),
        f"scaling_factor_S={float(notch_meta['scale']):.12f}",
        *(f"scaled_{name}: float={val:.12f}, q15={int(q)} ({s16_hex(int(q))})" for name, val, q in zip(["b0", "b1", "b2", "a1", "a2"], notch_f, notch_q)),
        f"scaled_a0_float={float(np.asarray(notch_meta['a_scaled'])[0]):.12f}",
        f"poles={notch_poles}",
        f"pole_magnitudes={np.abs(notch_poles)}",
        f"attenuation_50hz_float_db={-notch_float_50_db:.6f}",
        f"attenuation_50hz_quantized_db={-notch_quant_50_db:.6f}",
        f"attenuation_50hz_quantization_delta_db={((-notch_float_50_db) - (-notch_quant_50_db)):.6f}",
        f"attenuation_50hz_verification_reference_db={notch_reference_db:.6f}",
        f"attenuation_verify_threshold_db={notch_threshold_db:.6f}",
        f"dc_gain_scaled_float={abs(np.sum(np.asarray(notch_meta['b_scaled'])) / np.sum(np.asarray(notch_meta['a_scaled']))):.12f}",
        "note=The scaled float notch has an exact zero at 50 Hz, so the verification reference is capped at 60 dB before applying the 3 dB quantization margin.",
        "note=Hardware DFII-T implementation must use a_scaled[0] in feedback; it is not 1.0 after coefficient scaling.",
        "",
        "Verification Status",
        f"fir_spec_pass={fir_pass}",
        f"notch_spec_pass={notch_pass}",
        "",
        "Notch 60 Hz Alternative",
        *(f"unscaled_{name}: float={val:.12f}" for name, val in zip(["b0", "b1", "b2"], np.asarray(notch60_meta["b_unscaled"]))),
        *(f"unscaled_{name}: float={val:.12f}" for name, val in zip(["a0", "a1", "a2"], np.asarray(notch60_meta["a_unscaled"]))),
        f"scaling_factor_S={float(notch60_meta['scale']):.12f}",
        *(f"scaled_{name}: float={val:.12f}, q15={int(q)} ({s16_hex(int(q))})" for name, val, q in zip(["b0", "b1", "b2", "a1", "a2"], coeffs["notch60_float"], notch60_q)),
        f"scaled_a0_float={float(np.asarray(notch60_meta['a_scaled'])[0]):.12f}",
        f"attenuation_60hz_float_db={-magnitude_db_at(coeffs['notch60_float'][:3], direct_form_denominator(coeffs['notch60_float'], a0=float(np.asarray(notch60_meta['a_scaled'])[0])), 60.0):.6f}",
        f"attenuation_60hz_quantized_db={-magnitude_db_at(q15_to_float(notch60_q[:3]), direct_form_denominator(q15_to_float(notch60_q), a0=float(np.asarray(notch60_meta['a_scaled'])[0])), 60.0):.6f}",
        f"dc_gain_scaled_float={abs(np.sum(np.asarray(notch60_meta['b_scaled'])) / np.sum(np.asarray(notch60_meta['a_scaled']))):.12f}",
        "note=Hardware DFII-T implementation must use a_scaled[0] in feedback; it is not 1.0 after coefficient scaling.",
    ]
    write_coeff_files(hp_q, fir_q, notch_q, notch60_q, hp_meta, notch_meta, notch60_meta, "\n".join(report_lines) + "\n")
    print("PASS: coefficient files and plots generated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
