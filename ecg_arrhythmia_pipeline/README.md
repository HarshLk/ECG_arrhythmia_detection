# ECG Arrhythmia Pipeline

## Section 1 - Project Purpose
This repository is the Python ground-truth reference for an FPGA ECG arrhythmia detector implemented in Verilog RTL on a ZedBoard with a Xilinx Zynq-7000 XC7Z020. Every numeric artifact produced here is intended to be loaded into hardware directly or translated one-for-one into RTL logic. That includes filter coefficients, fixed-point arithmetic behavior, beat windows, CNN weights, and memory initialization files.

The hardware class encoding is fixed:

1. `00` = Normal (`N`)
2. `01` = Atrial fibrillation (`AF`)
3. `10` = Premature ventricular contraction (`PVC`)
4. `11` = Other (`O`)

## Section 2 - Hardware System Overview
The hardware pipeline is:

1. ADC: `scripts/03_generate_ecg_segments.py` and `scripts/08_verify_pipeline.py` use the exact 12-bit unsigned ADC format expected from the MCP3201, with baseline near `2047`.
2. Filter bank: `scripts/02_design_filters.py` designs the fixed-point-ready DC removal, highpass, lowpass, and notch stages used by the Verilog filter bank.
3. Pan-Tompkins: `scripts/04_pan_tompkins.py` implements the hardware-aligned derivative, squaring, moving-window integration, and adaptive threshold stages.
4. Beat buffer: `scripts/05_prepare_dataset.py` and `scripts/08_verify_pipeline.py` extract exact `180`-sample beat windows centered around detected R peaks.
5. CNN: `scripts/06_train_cnn.py` trains the fixed architecture, and `scripts/07_quantize_export.py` exports INT8 weights for hardware.
6. UART result path: `scripts/08_verify_pipeline.py` checks that the full software simulation produces class-majority outputs consistent with the intended UART class code.

## Section 3 - Dataset
The MIT-BIH Arrhythmia Database is the standard ECG benchmark hosted by PhysioNet and originally created by MIT and Beth Israel Hospital. It contains 48 half-hour ambulatory ECG records sampled at exactly `360 Hz`, with expert annotations marking heartbeat locations and rhythm morphology. This project uses the requested 45 MIT-BIH records for beat-level classes because the annotations are the accepted gold standard in arrhythmia detection work.

The MIT-BIH AF Database is used separately because atrial fibrillation is rhythm-level and is represented more authentically there than in the beat-level MIT-BIH arrhythmia set. AF records are also sampled at `250 Hz` or `360 Hz` depending on source formatting, so always inspect the loaded WFDB metadata before changing any assumptions. This pipeline uses the downloaded waveform directly and relies on the annotated AF episodes from the AFDB record files.

The AAMI class mapping used here is:

- Normal class `0`: `N`, `L`, `R`, `e`, `j`
- AF class `1`: AFDB beats inside AF rhythm segments
- PVC class `2`: `V`, `E`
- Other class `3`: `A`, `a`, `J`, `S`, `F`, `f`, `/`, `Q`

## Section 4 - Prerequisites and Installation
Requirements:

- Python `3.8+`
- TensorFlow `2.x`
- Packages listed in `requirements.txt`

Install with:

```bash
cd ecg_arrhythmia_pipeline
python3 -m pip install -r requirements.txt
```

## Section 5 - How to Run
Run the scripts in order from the project root:

1. `python3 scripts/01_download_data.py`
   Reads: nothing local, downloads PhysioNet records.
   Produces: `data/raw/mitdb/*` and `data/raw/afdb/*`.
   Typical runtime: network-dependent, usually several minutes.
2. `python3 scripts/02_design_filters.py`
   Reads: no prior files required.
   Produces: `filter_coefficients/*` and filter plots under `plots/filter_responses/`.
   Typical runtime: a few seconds.
3. `python3 scripts/03_generate_ecg_segments.py`
   Reads: raw WFDB data and filter outputs from script 02.
   Produces: `data/mem_files/*.mem` and segment plots.
   Typical runtime: under one minute.
4. `python3 scripts/04_pan_tompkins.py`
   Reads: MIT-BIH data and filter logic from script 02.
   Produces: verification metrics and plots under `plots/pan_tompkins/`.
   Typical runtime: a few minutes depending on record count.
5. `python3 scripts/05_prepare_dataset.py`
   Reads: full MIT-BIH and AFDB records, filter chain, Pan-Tompkins detector.
   Produces: `data/segments/*.npy`.
   Typical runtime: several minutes to tens of minutes.
6. `python3 scripts/06_train_cnn.py`
   Reads: prepared dataset arrays.
   Produces: `weights/cnn_weights_float.h5`, training history, training plots, confusion matrix.
   Typical runtime: hardware-dependent, usually minutes to an hour.
7. `python3 scripts/07_quantize_export.py`
   Reads: trained Keras model and training/test arrays.
   Produces: `weights/cnn_weights_int8.tflite`, layer `.mem` files, and `weights/cnn_weights.coe`.
   Typical runtime: a few minutes.
8. `python3 scripts/08_verify_pipeline.py`
   Reads: filter functions, dataset, trained models, `.mem` files, `.coe` file.
   Produces: printed pass/fail verification summary.
   Typical runtime: under a few minutes once artifacts exist.

## Section 6 - Output Files Reference
| Filename | Location | Description | Format | Hardware Use |
|---|---|---|---|---|
| `ecg_normal.mem` | `data/mem_files/` | 1800-sample normal ECG playback segment | 1800 lines, 3-digit uppercase hex, 12-bit unsigned | Read by Verilog with `$readmemh` for deterministic stimulus |
| `ecg_af.mem` | `data/mem_files/` | 1800-sample AF playback segment | Same as above | AF stimulus for playback module |
| `ecg_pvc.mem` | `data/mem_files/` | 1800-sample PVC playback segment | Same as above | PVC stimulus for playback module |
| `ecg_other.mem` | `data/mem_files/` | 1800-sample Other playback segment | Same as above | Other-class stimulus |
| `fir_lowpass_coeffs.mem` | `filter_coefficients/` | 33 lowpass FIR taps in Q1.15 | 4-digit signed hex per line | Loaded into FIR tap ROM or constants |
| `iir_highpass_coeffs.txt` | `filter_coefficients/` | Q1.15 biquad coefficients | Text `b0,b1,b2,a1,a2` values | Copied into RTL localparams or coefficient memory |
| `iir_notch_coeffs.txt` | `filter_coefficients/` | 50 Hz and 60 Hz notch biquad coefficients | Text coefficients | Used for notch biquad configuration |
| `coefficients_report.txt` | `filter_coefficients/` | Human-readable design verification report | Text | Design review and stability sign-off |
| `cnn_weights_float.h5` | `weights/` | Full-precision trained Keras model | HDF5 | Software reference only |
| `cnn_weights_int8.tflite` | `weights/` | Quantized inference model | TFLite flatbuffer | Software reference for INT8 hardware behavior |
| `conv1_weights.mem` | `weights/` | INT8 Conv1 weights | 2-digit uppercase hex per line | `$readmemh` for conv layer BRAM or ROM |
| `conv2_weights.mem` | `weights/` | INT8 Conv2 weights | Same | Conv2 weight memory |
| `fc1_weights.mem` | `weights/` | INT8 FC1 weights | Same | FC1 weight memory |
| `fc2_weights.mem` | `weights/` | INT8 FC2 weights | Same | FC2 weight memory |
| `cnn_weights.coe` | `weights/` | Concatenated all-layer BRAM initialization image | Xilinx `.coe` text | Imported into Vivado Block Memory Generator IP |
| `training_history.npy` | `weights/` | Epoch-by-epoch metrics | NumPy dictionary | Software analysis |
| `confusion_matrix.png` | `plots/` | Test confusion matrix | PNG | Report artifact |

For the ADC playback files, `2047` corresponds to the centered ECG baseline, values near `3275` represent approximately `+1.65 V` relative excursion after scaling, and values near `819` represent approximately `-1.65 V` relative excursion after scaling. The playback files are unsigned because the MCP3201 is unsigned.

## Section 7 - How to Interpret Results
Good outputs look like this:

- Filter responses: low-frequency baseline and 50 Hz interference should be strongly suppressed while QRS energy remains intact.
- For the fixed 33-tap FIR lowpass, judge success by quantization loss relative to the float design, not by an absolute 40 dB attenuation target at 50 Hz. The script measures the float attenuation and requires the Q1.15 version to stay within 3 dB of it, and it measures passband ripple below 35 Hz and requires the Q1.15 version to stay within 1 dB of that ripple.
- For the notch filter, judge success using the scaled hardware-realizable design reported in `coefficients_report.txt`. The script reports both scaled-float and scaled-Q1.15 attenuation at the notch frequency and verifies that quantization does not degrade the notch by more than 3 dB.
- Pan-Tompkins: sensitivity and positive predictivity should both be above `99%` on the verification records.
- CNN: validation accuracy should exceed `95%`, with `97%+` being the intended target.
- Confusion matrix: the diagonal should dominate. Off-diagonal leakage shows which classes the hardware CNN is likely to confuse.
- Verification test 6: if a segment does not vote to its expected majority class, either the memory stimulus is poor, the detector is misaligned, or the exported INT8 weights do not match the assumed hardware ordering.

## Section 8 - Hardware Replicability Notes
Q1.15 was chosen because it maps efficiently into 16-bit FPGA arithmetic while still providing fine fractional resolution of `2^-15`. Convert a float coefficient to Q1.15 with:

```text
q15 = clip(round(float_value * 32768), -32768, 32767)
```

Use `$readmemh` in Verilog to load `.mem` files. The FIR coefficient file uses signed 16-bit hex words, and the ECG playback files use unsigned 12-bit hex words. The `.coe` file is for the Xilinx Block Memory Generator; in Vivado, point the IP to `weights/cnn_weights.coe` and ensure the configured depth matches `22,372`.

DFII-T is used for the IIR sections because it minimizes state storage and maps directly to a compact hardware structure. Direct Form I would require more registers and usually has less attractive FPGA resource behavior for this use case. Symmetric FIR tap folding matters because the 33-tap lowpass is symmetric, so paired taps can share an add-before-multiply structure and roughly halve multiplier demand. Splitting the dataset by record, not by beat, is required to avoid leakage where nearly identical beats from the same subject appear in both training and test sets.

The FIR lowpass design is hardware-fixed at 33 taps with a Kaiser `beta=4.0` window. That resource budget is what enables the folded 17-multiplier implementation, but it also means the transition from 40 Hz to 50 Hz is too sharp to demand an absolute 40 dB stopband target. The correct hardware check is whether Q1.15 quantization stays close to the float design that the hardware is actually implementing, which is why the script compares measured attenuation and ripple against the float response instead of a hardcoded unattainable number.

The notch biquad requires an additional hardware scaling step because the analytic coefficients contain values with magnitude greater than or equal to `1.0`, which Q1.15 cannot represent. The script therefore divides both numerator and denominator by a scaling factor `S` before quantization so that all scaled coefficients fit in `(-1, 1)`. This keeps the transfer function form consistent for hardware export, but it means the DFII-T implementation must use the scaled `a0` term explicitly in the output and feedback path; `a0` is no longer `1.0`. The exported `iir_notch_coeffs.txt` file and `coefficients_report.txt` both record that scaling factor and the required `a0` value for RTL implementation.

## Section 9 - Troubleshooting
- If `wfdb` download fails, rerun `scripts/01_download_data.py`. PhysioNet failures are often transient. Confirm outbound network access and that `data/raw/` is writable.
- If CNN validation accuracy is below `90%`, inspect class balance from `scripts/05_prepare_dataset.py`, confirm Pan-Tompkins alignment, and verify that the windows are centered on true R peaks.
- If the IIR stability check fails, do not continue to RTL. Revisit coefficient quantization or the chosen structure before using the filter in hardware.
- If verification test 6 fails for one class, inspect the corresponding `.mem` segment plot and check whether Pan-Tompkins detects enough beats in that segment.
- If the `.coe` count is not `22,372`, the export order or parameter extraction is wrong. Check layer ordering and confirm no extra tensors were appended.
