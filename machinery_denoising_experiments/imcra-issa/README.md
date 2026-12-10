# IMCRA-ISSA reproduction on IDMT–DataSEC

For a separate source-informed IMCRA variant and its completed Data A
same-test comparison, see [paper_informed/README.md](paper_informed/README.md).

## Separate PF experiment on public Data A

`prepare_pf_44k.py` creates **our own** 3-second PF benchmark from the five
60-second Data A recordings. These are five bearing conditions from one test
rig, not five independent machines. The original 51.2 kHz `.mat` files remain
unchanged. TorchAudio's Kaiser-windowed sinc resampler converts each complete
recording to 44.1 kHz before cutting it into 20 nonoverlapping clips. This
matches the existing PF frontend but removes frequencies above the 22.05 kHz
Nyquist limit. Upsampling later cannot recover them.

For each condition, clips 0–12 are training, clip 13 is an unused 3-second
guard, clips 14–16 are validation, clip 17 is another guard, and clips 18–19
are test. Thus there are 65/15/10 unique clean train/validation/test clips.
Each usable clip is mixed once with independently drawn white Gaussian noise
at each of −20, −15, −10, −5, 0, +5, +10, +15, and +20 dB, giving
585/135/90 pairs. Noise seeds, exact clip ranges, source hashes, waveform
paths, and target/achieved SNRs are saved in `dataset_a_pf_44k/`. The global
log-Mel mean and standard deviation use unique clean **training** clips only.
Float WAV files avoid clipping the loud negative-SNR mixtures.

`train_pf_data_a.py` uses the same three-stage, direct-normalized-log-Mel PF
architecture, 3-pair batch, 10 epochs, AdamW learning rate 1e-5, and
validation-selected checkpoint procedure as the prior IDMT experiment. It
starts from `pyramid_flow_model`, not the IDMT-finetuned checkpoint. Submit
from the project root with
`sbatch machinery_denoising_experiments/imcra-issa/train_pf_data_a.slurm`.
Outputs go to `runs/pf_data_a_44k_seed42/`.
`evaluate_pf_data_a.py` runs the validation-selected checkpoint on the 90
held-out mixtures with eight Euler steps per PF stage, reporting normalized
log-Mel MSE overall and by input SNR/bearing condition. The corresponding
`evaluate_pf_data_a.slurm` job can be submitted with an `afterok` dependency
on training. It saves MSE results in `test_eval/test_results.csv`; this is a
Mel-domain result, not a waveform or segmental SNR measurement.

The first completed run used Slurm training job 50614 and evaluation job
50618. The epoch-10 checkpoint had validation loss 0.041459. On the 90 held-out
mixtures, noisy/PF mean normalized log-Mel MSE was 2.907799/0.232832, a
91.99% reduction; 88/90 pairs improved. The two regressions were the +20 dB
mixtures of the two `inner_0p3` test clips. These figures are specific to the
declared split, noise realizations, resampling and Mel metric; they are not
the paper's waveform-SNR results.

### Same-test waveform SNR comparison

`compare_data_a_snr.py` scores these same 90 test pairs after reconstructing
the saved PF predictions with inverse Mel power and **noisy STFT phase**, and
after running the documented `imcra_issa.py` reproduction on the same noisy
waveforms. It uses a clean-reference waveform SNR and 1024-sample,
nonoverlapping segmental SNR, averaging clip dB values. The 1024-sample
segment choice is ours because the paper does not fully define it. Outputs,
including individual FLOAT WAVs, are under
`runs/pf_data_a_44k_seed42/data_a_snr_comparison/`.

| Method | Mean output waveform SNR (dB) | Mean segmental SNR (dB) | Mean output normalized log-Mel MSE |
| --- | ---: | ---: | ---: |
| Noisy input | 0.000 | −0.141 | 2.908 |
| Our IMCRA-ISSA reproduction | −1.600 | −1.571 | 3.365 |
| PF + inverse Mel + noisy phase | 4.383 | 4.517 | 0.237 |

PF reconstruction scored higher than our IMCRA-ISSA reproduction on all
90 pairs, but scored higher than the original noisy waveform on only 58/90.
In particular, PF output SNR at +20 dB input was 6.230 dB, indicating
substantial high-SNR waveform distortion despite low Mel error. The published
IMCRA-ISSA Data A output SNR at −20/0/+20 dB is 24.98/31.98/27.61 dB,
respectively, versus −11.24/0.85/1.45 dB for **our** implementation on
**our** test mixtures. This gap does not establish that PF beats the published
method. The authors' excerpts and implementation are unavailable, our
reproduction has documented parameter assumptions, and PF reconstruction
adds a nonunique inversion/phase procedure. The held-out waveforms do provide
a direct, same-test comparison of these two local implementations.

This benchmark does **not** reproduce Liu et al.'s unspecified 18.75-second
selections, noise realization, SNR grid, or sampling rate. The split tests
later time regions of the same five recordings, so it does not measure
generalization to unseen rigs or independent recordings. PF estimates a
clean signal across all five bearing conditions; whether the small set of
unique clips suffices must be judged on held-out results.

## Public Data A recordings and declared excerpt

The official Jung et al. [Mendeley Data v6 acoustic archive](https://data.mendeley.com/datasets/ztmf3m7h5x/6) is saved as `acoustic.zip`; its five no-load `.mat` recordings are extracted in `dataset_a_acoustic/`. Each contains 60 seconds at 51.2 kHz. Liu et al. report using 18.75 seconds per condition but do not identify the interval. `prepare_dataset_a.py` makes a reproducible **assumed** selection: samples `[0, 960000)` from each file, or the first 18.75 seconds, written to `dataset_a_first_18_75s/` as 32-bit floating-point WAVs without resampling or amplitude normalization. `selection.json` records source/output hashes and sample ranges. The five outputs total 93.75 seconds, matching the paper's reported duration, but **there is no evidence these are the same excerpts the authors selected**.

This selection alone does not establish an independent train/test split. Any PF training from these recordings needs a separate split design that keeps nearby or overlapping windows from crossing partitions and states the limits of testing on portions of the same five recordings.

This folder contains a **documented reproduction**, not the authors' code or a claim of exact replication. It runs only the denoising stage of Yu Liu et al., *Acoustic fault diagnosis method for rotating machinery based on improved spectral subtraction and CNN-TCN model*, *Measurement* 256 (2025), 118482, DOI [10.1016/j.measurement.2025.118482](https://doi.org/10.1016/j.measurement.2025.118482). The paper PDF is in `../research papers/Acoustic fault diagnosis method.pdf`. The original IMCRA noise estimator is described by [Cohen (2003)](https://www.ee.technion.ac.il/Sites/People/IsraelCohen/Publications/SAP_Sep2003.pdf).

The denoiser receives the **existing noisy waveform only**; it does not use the clean target or an isolated DataSEC noise file. The clean waveform is loaded only to score the result. There is no model training, new mixture generation, CNN, or CEEMDAN in this experiment.

## Paper specification versus reproduction choices

| Element | From Liu et al. | Choice in this implementation and why |
| --- | --- | --- |
| Method | IMCRA power-spectrum noise estimate, two passes of frequency/time smoothing and minimum tracking (Eqs. 1–11); power-domain spectral subtraction (Eq. 12); adaptive subtraction factor (Eq. 14). | Implement these stages in `imcra_issa.py`. |
| Subtraction parameters | Sensitivity analysis reports α = 5 and β = 0.0001. Eq. 14 also defines α = α₀ − SNR/s. | Use α₀ = 5, β = 0.0001, estimated frame SNR, and assumed slope s = 20 dB per unit. Clamp SNR to [−20, 20] dB and α to [1, 6] so the under-specified rule is bounded. These are **not** author-specified bounds or slope. |
| Noise floor | Eq. 12 is printed with branch inequalities that would subtract more power in the below-noise branch and use the floor in the above-noise branch. | Use the physically consistent nonnegative rule `max(noisy_power − α × noise_power, β × noise_power)`. This resolves an apparent equation error; it is **not** confirmed against the authors' code. |
| Time-frequency transform | The paper states framing, a Hamming-weighted frequency smoother and a value of 512 near its smoothing-window description, but does not completely specify FFT size, hop, synthesis window, or how 512 applies to frequency smoothing. | Use a 2048-point Hann STFT, 512-sample hop and overlap-add synthesis, matching the existing machinery experiment's time/frequency resolution. Use a five-bin Hamming frequency smoother; interpreting 512 as a frequency-bin width would obscure machinery tones. The five-bin width is an assumption. |
| IMCRA constants | Eqs. 1–11 introduce smoothing factors, minimum bias, and decision thresholds without a complete numeric configuration. The paper gives a piecewise prior absence probability, then references a presence probability without its formula. | Time/noise smoothing = 0.8; 1-second causal minimum window; bias = 1.5; thresholds γ₀ = 4.6, ξ₀ = 1.67, γ₁ = 3; decision-directed prior smoothing = 0.98. Use the standard Bayesian complex-Gaussian presence probability. All these numeric choices are **reproduction assumptions**. |
| Initialization | No fully specified starting noise spectrum or noise-only segment. | Initialize from the first noisy STFT frame; use an epsilon floor. This permits blind application without access to the clean/noise sources. It can be biased when a clip starts with engine sound. |
| Reconstruction | Filtered audio is reconstructed by inverse time-frequency transform. | Retain noisy STFT phase, invert STFT and retain the input sample count; phase handling is an assumption. |
| Dataset and scoring | Their Data A uses 51.2 kHz bearing recordings with added Gaussian noise and waveform output SNR/segmental SNR. | Use **our** 159 existing held-out 44.1 kHz, 3-second IDMT–DataSEC mixtures. `common.evaluate_waveform_method` scores normalized log-Mel MSE with exactly the same PF evaluation frontend and also records waveform SNR. Thus resulting numbers are a **new cross-method comparison on our data**, not a reproduction of their published table. |

None of the assumed constants is selected by looking at test scores. If we later tune settings, that must use only the existing validation split, with settings frozen before rerunning the 159-item test.

## Run

From `machinery_denoising_experiments` in the project `pyramid` environment:

```bash
python imcra-issa/run.py --limit 2  # quick smoke check, outputs under imcra-issa/smoke/
python imcra-issa/run.py            # all 159 test mixtures
```

The full run writes `imcra-issa/results.csv`, `imcra-issa/summary.txt`, output waveforms under `imcra-issa/wav/`, and PF-compatible normalized log-Mel arrays under `imcra-issa/norm_mel/`. `--limit` writes a separate smoke output and does not overwrite the full result. Per-sample MSE, waveform SNR, metadata groups and runtimes use the shared evaluation code in `../common.py`.

**Interpretation limit:** workshop noises are structured and nonstationary, unlike the Gaussian noise in Liu et al.'s Data A experiment. A poor or strong result here tests cross-noise transfer of this reproduction; it does not verify or refute the paper's reported Data A scores.

## Fixed-default test result

The 159-item test run with the assumptions above produced mean noisy normalized log-Mel MSE **2.761666** and mean denoised MSE **4.716227**: a **70.77% increase** in error. **28/159** items improved. Mean waveform SNR changed from **0.189 dB** to **−0.736 dB**. These results are stored in `results.csv` and `summary.txt`; the source mixture and clean reference were unchanged.

This result says the particular documented reproduction is a poor match for these short IDMT–DataSEC mixtures. It does **not** establish that the authors' implementation has the same behavior. The first-frame noise initialization can absorb motor sound, and the paper leaves important details unspecified. Any alternative setting should be selected on validation data and evaluated as a separately named, frozen variant, rather than silently replacing this test result.

## OSA, MCRA-OSA, and PF comparison on IDMT–DataSEC

`run_comparators.py` applies two further **documented reproductions** to the same 159 existing test mixtures. The paper names OSA and MCRA-OSA as denoising comparators in Tables 6–7 but does not give a complete parameter specification for either. Their common power-domain subtraction is `max(noisy_power − α × estimated_noise_power, β × estimated_noise_power)`, with α = 5 and β = 0.0001 held equal so the noise-estimation method is the main difference. Those parameter values come from the paper's **IMCRA-ISSA** sensitivity analysis; applying them to the other methods is our comparison choice, not a reported OSA or MCRA-OSA setting.

- **OSA:** estimate one fixed noise spectrum from the lowest 20% of power values per frequency bin in each noisy clip. The 20% quantile is our practical assumption because there is no known noise-only interval in these mixtures. It uses no clean target or isolated DataSEC noise recording.
- **MCRA-OSA:** use [Cohen and Berdugo's one-pass MCRA idea](https://www.ee.technion.ac.il/Sites/People/IsraelCohen/Publications/SPL0102.pdf): frequency/time smoothing, causal minimum tracking, signal-presence control, and a recursive noise update. The five-bin Hamming smoother, 0.8 temporal/noise smoothing, 1-second minimum window, 1.5 minimum bias, presence threshold 3, presence smoothing 0.2, and first-frame initialization are our explicit defaults. It does not use the second IMCRA pass.
- **SSA:** include the already computed `../01_spectral_subtraction/results.csv` as a *pyroomacoustics library baseline*. Its [published gain rule](https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.denoise.spectral_subtraction.html) differs from the paper's power-subtraction equation, so it is not labeled an exact recreation of the paper's SSA.

All methods use the existing 44.1 kHz, 3-second waveforms and the shared `common.evaluate_waveform_method` scoring. `build_comparison.py` checks that all methods have the same 159 test IDs and noisy log-Mel MSE, then writes `idmt_comparison.csv`, including PF's saved test result. **Waveform SNR is available for noisy input and waveform-output methods. PF currently saves log-Mel outputs, so PF waveform SNR is left empty.** The paper's published SNR values come from a different bearing dataset with Gaussian noise and cannot be placed in this IDMT results table.

```bash
python imcra-issa/run_comparators.py
python imcra-issa/build_comparison.py
```

## PF waveform SNR via explicit audio reconstruction

Run `python imcra-issa/pf_waveform_snr.py`, followed by `python imcra-issa/build_comparison.py`.
The script uses all 159 cached predictions from `../2d_cnn_classifier/pf_predictions`,
checking pair IDs, saved clean/noisy features against the waveform frontend, and
per-pair prediction MSE against the original PF test results. PF is not retrained.

Reconstruction reverses global normalization, computes `max(exp(log_mel) - 1e-6, 0)`,
then uses TorchAudio `InverseMelScale` with the matching HTK filterbank (128 Mel
bands, 44.1 kHz, 2048 FFT, no filterbank normalization). Its `gels` least-squares
solution is clamped nonnegative by TorchAudio. The square root of the reconstructed
power is combined with **the noisy observation's STFT phase**, and inverse STFT
uses a periodic Hann window, hop 512, centered frames, and length 132300.
Clean phase never enters the PF output. FLOAT WAVs preserve the evaluated samples
without clipping or peak normalization. Full provenance is in
`pf_waveform_snr/config.json`, with prediction hashes in the per-pair results.

This measures **PF plus a specified reconstruction method**. Mel inversion is
underdetermined and PF does not predict phase, so it is not a unique SNR intrinsic
to the original Mel prediction. The comparison table retains the direct-Mel PF
row and adds a separate reconstructed-waveform row; that row's Mel MSE is measured
after converting its reconstructed waveform back to Mel.

Observed results for 159 IDMT–DataSEC test mixtures:

| Quantity | Mean over clips |
| --- | ---: |
| Original noisy waveform SNR | 0.188667 dB |
| PF + inverse Mel + noisy phase waveform SNR | 5.262955 dB |
| Waveform SNR gain | 5.074288 dB |
| Samples with improved waveform SNR | 147/159 |
| Noisy Mel round-trip control SNR against clean reference | -0.048143 dB |
| Clean Mel + clean phase round-trip control SNR | 12.160133 dB |
| Direct PF normalized log-Mel MSE | 0.4719995 |
| Reconstructed PF waveform normalized log-Mel MSE | 0.5190071 |

Both controls use the same inverse-Mel transform. The clean round-trip is a
reference-only conversion diagnostic, not a theoretical upper bound or a PF
prediction. SNR uses the same clean-reference waveform error formula as the DSP
baselines, averaged in dB over clips; these are not segmental-SNR values.

`build_comparison.py` additionally reports **segmental SNR** for every saved
waveform. Following the paper's Eq. (21), it averages `10 log10(clean frame
energy / error frame energy)` over frames within each clip, then averages over
the 159 clips. The paper does not specify segment length, overlap, silence
handling, or clipping for this metric. Our declared settings are **1024-sample
non-overlapping frames** at 44.1 kHz, drop the final incomplete frame, add
`1e-12` to both frame energies, include all frames, and do not clip frame SNRs.
Under this definition, noisy input segmental SNR is **1.927 dB** and PF plus
inverse Mel/noisy phase is **5.393 dB**, a **3.466 dB** gain. These values
should not be presented as exact replicas of the paper's segmental SNR table.
