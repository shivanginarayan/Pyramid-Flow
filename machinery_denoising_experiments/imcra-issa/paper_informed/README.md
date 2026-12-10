# Paper-informed IMCRA–ISSA sensitivity comparison

This is a separate **independent reproduction**, not Liu et al.'s code and not
an exact rerun of their experiment. `../imcra_issa.py` and its results remain
unchanged. Run `python ../compare_cited_data_a.py` from this directory (or
`python machinery_denoising_experiments/imcra-issa/compare_cited_data_a.py`
from the repository root). Results are written to
`../runs/pf_data_a_44k_seed42/data_a_cited_imcra_comparison/`.

## What the papers actually supply

| Detail | Source | Used here |
| --- | --- | --- |
| Two IMCRA smoothing/minimum-tracking passes; probabilistic signal presence; recursive noise update; subwindow minimum tracker | [Cohen 2003, Eqs. 7–12, 14–29 and Fig. 1](https://israelcohen.com/wp-content/uploads/2018/05/SAP_Sep2003.pdf) | Implemented in `../imcra_issa_cited.py`. The first pass excludes likely signal bins from the second frequency smoother. |
| IMCRA constants at **16 kHz speech**: three-bin Hanning smoother (`w=1`), α_s=0.9, U=8, V=15, D=120 frames, B_min=1.66, γ_0=4.6, γ_1=3, ζ_0=1.67, prior-SNR α=0.92, α_d=0.85, bias β=1.47 | [Cohen 2003, Table I](https://israelcohen.com/wp-content/uploads/2018/05/SAP_Sep2003.pdf) | All listed numeric values except V/D are used directly. With our 44.1 kHz/512-hop STFT, V=11 gives D=88 frames (~1.02 s), near the original 0.96 s. |
| MCRA's one-pass minimum-controlled noise update and roughly 1-second tracking | [Cohen & Berdugo 2002](https://www.ee.technion.ac.il/Sites/People/IsraelCohen/Publications/SPL0102.pdf) | Historical precursor and cross-check. Its separate MCRA parameter values are **not** mixed into IMCRA. |
| Power spectral subtraction, empirical α=5 and spectral floor β=0.0001; α=α_0−SNR/s | [Liu et al. 2025](https://doi.org/10.1016/j.measurement.2025.118482) | Both α policies are evaluated and named separately. Cohen's β=1.47 corrects the *noise estimate*; Liu's β=0.0001 floors *output spectral power*. They are not interchangeable. |
| SNR-dependent oversubtraction as a historical design | Berouti et al. 1979, `../../research papers/cited papers/19_ENHANCEMENT OF SPEECH CORRUPTED BY ACOUSTIC NOISE.pdf` | Motivates a sensitivity variant, but does not supply Liu's missing slope `s`. |

## Choices still made by us

| Choice | Value and implication |
| --- | --- |
| STFT and synthesis | 2048-point Hann, 512-sample hop at 44.1 kHz, overlap-add with noisy phase. Cohen's speech experiment instead used 512-sample Hamming windows and 128-sample updates at 16 kHz. Liu does not give a complete transform configuration. |
| Frequency Hanning | Symmetric normalized three-bin weights `[0.25, 0.5, 0.25]`, replicated at boundary. This interprets `w=1` without letting a length-three `numpy.hanning` collapse to a single center bin. |
| Minimum history | Eight completed 11-frame subwindows plus the active subwindow, adapting Cohen's ~1-second timescale to our hop duration. Initial minima and noise use the first noisy frame, with no oracle noise-only segment. |
| Adaptive α | α_0=5, assumed slope `s=5`, capped to [1,6]. This gives α=1 at an estimated +20 dB. The SNR estimate is the current frame's excess power over the estimated noise; Liu does not fully specify this calculation. |
| Fixed α sensitivity | α=5 throughout, using the numerical value explicitly reported by Liu without guessing the slope. This is a separate sensitivity run, not a test-set-selected winner. |
| Liu Eq. 12 ambiguity | Use `max(noisy_power − α × noise_power, 0.0001 × noise_power)` to ensure a nonnegative output; the printed branch order is ambiguous. |
| Evaluation | Exactly the same 90 Data A test mixtures, PF reconstruction, waveform SNR, 1024-sample segmental SNR and normalized log-Mel MSE as `../compare_data_a_snr.py`. These 3-second 44.1-kHz excerpts and noise realizations are **ours**, not Liu's 18.75-second/51.2-kHz test signals. The two variants were evaluated after prior test results were known and are therefore exploratory. |

Neither cited Cohen paper specifies Liu's complete IMCRA–ISSA pipeline. The
1980s spectral-subtraction paper cannot fill Liu's missing transform or SNR
details. The extra citations narrow some estimator choices, but they do not
validate equivalence to the published method. A paper claim should read
“PF exceeded our paper-informed IMCRA–ISSA reproduction on the same held-out
mixtures,” with the exact score table and assumptions shown alongside it.

## Completed 90-pair comparison

| Method | Mean waveform SNR (dB) | Mean segmental SNR (dB) | Mean normalized log-Mel MSE |
| --- | ---: | ---: | ---: |
| Noisy input | 0.000 | −0.141 | 2.908 |
| Earlier local IMCRA–ISSA reproduction | −1.600 | −1.571 | 3.365 |
| Source-informed, adaptive α (assumed s=5) | −0.981 | −0.802 | 4.593 |
| Source-informed, fixed α=5 | −1.123 | −0.955 | 4.369 |
| PF + inverse Mel + noisy phase | 4.383 | 4.517 | 0.237 |

Both source-informed variants improve waveform SNR relative to the earlier
local reproduction, but neither improves mean waveform SNR over the unprocessed
noisy input. Both increase mean log-Mel error relative to the earlier
reproduction. Each new variant improves waveform SNR on 48/90 pairs relative
to noisy. PF improves it on 58/90. These outcomes support a same-test
comparison with **these implementations**, while showing that adding cited
settings alone does not reproduce the paper's much higher published SNR.
