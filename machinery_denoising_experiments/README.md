# Machinery Denoising Experiments

This folder adds controlled experiments around the completed direct-mel Pyramidal Flow (PF) machinery-denoising result.

## Current PF reference

- train / validation / test pairs: **711 / 158 / 159**
- noisy mean normalized log-mel MSE: **2.761666**
- PF mean normalized log-mel MSE: **0.471999**
- relative reconstruction-error reduction: **~82.9%**
- improved samples: **159 / 159**

All new baselines use the same test manifest, clean target, 44.1 kHz / 3 s audio length, 2048 FFT, 512 hop, 128 mel bins, and clean-training global normalization used by PF.

## Experiment files

### `00_check_dataset.py`
Run first. Verifies split counts, metadata columns, and whether clean/noisy WAV paths exist.

```bash
python 00_check_dataset.py
```

Expected: **711 train / 158 validation / 159 test**.

### `01_spectral_subtraction.py`
Standard documented `pyroomacoustics` spectral-subtraction baseline.

```bash
python 01_spectral_subtraction.py
```

Outputs WAVs, normalized log-mels, per-sample MSE/SNR/runtime, and grouped metadata.

### `02_iterative_wiener.py`
Published `pyroomacoustics` iterative-Wiener baseline.

```bash
python 02_iterative_wiener.py
```

**Paper caveat:** this implementation uses LPC and speech/noise activity assumptions. Report it as a published library baseline, not a machinery-specific Wiener method.

### `03_imcra_issa_EXACT_REPRODUCTION_TODO.py`
Historical placeholder for an exact author-code reproduction of Liu et al.'s IMCRA-ISSA.

The runnable, documented **approximate reproduction** is now in [`imcra-issa/`](imcra-issa/README.md). It implements two-pass IMCRA and adaptive power subtraction, explicitly labels assumptions where the paper is underspecified, and evaluates the same 159 existing IDMT–DataSEC test mixtures. Its fixed-default result is recorded there. Do not present that result as an exact reproduction of the paper's published numbers.

### `04_denoising_autoencoder.py`
Simple learned baseline using exactly the same noisy-clean train/validation/test split and normalized log-mel representation.

```bash
python 04_denoising_autoencoder.py
```

### `05_fault_preservation.py`
Trains a small classifier only on **clean training motor signals**, then compares whether clean/noisy/denoised signals preserve good/broken/heavy-load information.

```bash
python 05_fault_preservation.py
```

This is one of the most important downstream tests: a denoiser can lower global MSE while accidentally deleting fault cues.

### `06_export_existing_pf_predictions.py`
Converts already-saved PF prediction tensors to a standardized normalized log-mel format:

```bash
python 06_export_existing_pf_predictions.py
```

Output:

`~/Pyramid-Flow/machinery_denoising_experiments/pf_export/norm_mel/0000.npy ... 0158.npy`

The exporter can reverse the current `pixel_unshuffle(4)` packing using `pixel_shuffle(4)` and crop the padded 288 frames back to 259.

### `07_fullflow_vs_pf_ablation_TODO.py`
Reserved for the **ordinary/full-resolution Flow Matching vs Pyramidal Flow** ablation.

This needs the exact current PF training entry point so that only the pyramid is changed. Do not guess a stage schedule and call it a controlled ablation.

### `08_runtime_and_quality_summary.py`
Aggregates finished baseline MSE and runtime.

```bash
python 08_runtime_and_quality_summary.py
```

### `09_compare_by_snr_noise_state.py`
Creates grouped results by:

- −6 / 0 / +6 dB
- workshop noise class
- good / broken / heavy-load state

```bash
python 09_compare_by_snr_noise_state.py
```

### `10_pf_results_reference.py`
Frozen copy of the PF numbers already obtained, so the current result is not lost while baselines are added.

## Recommended order now

```bash
cd ~/Pyramid-Flow/machinery_denoising_experiments
python 00_check_dataset.py
python 01_spectral_subtraction.py
python 02_iterative_wiener.py
python 04_denoising_autoencoder.py
python 06_export_existing_pf_predictions.py
python 05_fault_preservation.py
python 08_runtime_and_quality_summary.py
python 09_compare_by_snr_noise_state.py
```

Then do:

1. resolve remaining IMCRA-ISSA details with author code or correspondence if exact reproduction is needed;
2. full-resolution Flow vs PF ablation.

## Install

Inside the environment you use for the project:

```bash
pip install -r requirements.txt
python -c "import pyroomacoustics as pra; print(pra.__version__)"
```

## Fair-comparison rules

1. Keep the **159 test pairs fixed** for every method.
2. Do not tune parameters on test data.
3. If DSP hyperparameters are tuned, use validation only.
4. Use the same clean target and exact same log-mel transform for MSE.
5. Keep PF's global clean-training normalization fixed.
6. Report runtime honestly; DSP will likely be substantially faster.
7. Do not claim PF beats DSP until the measurements show it.
