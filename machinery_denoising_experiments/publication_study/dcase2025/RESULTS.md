# DCASE 2025 external benchmark — completed 2026-11-18

The fixed protocol was written before scoring. Four public development machine types, 100 normal references and 200 official test files per type, were evaluated using 3-second crops. Source and target are domain labels, not demonstrated independent machine populations. These are not official DCASE leaderboard results. Data and pretrained-model caveats are in [PROTOCOL.md](protocol/PROTOCOL.md).

## Main result

No enhanced-only or dual-view branch met the predeclared gate on either diagnostic control. In particular, three-stage PF did not outperform the unprocessed input consistently in both source and target domains on three of four machine types while meeting the pAUC condition. This is an exploratory negative result for these checkpoints, preprocessing, detectors and benchmark; it does not prove that pyramidal flow cannot help other tasks or trained settings. All 12 detector/method gate decisions are in `results/analysis/gate.csv`.

Macro means across four machine types:

| Detector / input | Source AUROC | Target AUROC | Pooled pAUC |
| --- | ---: | ---: | ---: |
| Cosine 1-NN / noisy | 0.5714 | 0.5653 | 0.5242 |
| Cosine 1-NN / three-stage PF | 0.5756 | 0.5297 | 0.5063 |
| Cosine 1-NN / single-scale PF | 0.5741 | 0.5385 | 0.5136 |
| Cosine 1-NN / FlowSE | 0.5105 | 0.4992 | 0.4992 |
| Diagonal Gaussian / noisy | 0.5394 | 0.5410 | 0.5067 |
| Diagonal Gaussian / three-stage PF | 0.5252 | 0.5452 | 0.4980 |
| Diagonal Gaussian / single-scale PF | 0.5429 | 0.5507 | 0.5067 |
| Diagonal Gaussian / FlowSE | 0.5192 | 0.5142 | 0.5011 |
| Frozen BEATs waveform 1-NN | 0.6026 | 0.5364 | 0.5125 |

The BEATs row is a different pretrained raw-waveform pipeline, not an evaluator applied to enhanced Mels. Its potential pretraining overlap with public benchmark audio is unknown. Its AUROC shows the simple matched-feature baselines are not the only available diagnostic view, but BEATs is also near chance for some types and metrics. Averages hide differing machine-level outcomes; consult `results/analysis/per_machine.csv` and `results/beats_waveform/per_machine.csv`. The score-average fusion results are in the same table and do not meet the gate.

## Verification and limitations

- Dataset archives matched the four official MD5s; the BEATs checkpoint matched its pinned SHA-256; 1,200 input files passed format, finite-value, count and distinct-file checks.
- Original three-stage output exactly reproduced 10 previously saved IDMT samples. Each export and BEATs had a successful smoke check. All 3,600 denoised arrays and 11,200 unique scoring rows exist. All 56 reported source/target AUROC and pooled pAUC metric rows were recomputed from saved scores to floating-point precision. When loading score CSVs with pandas, use `float_precision='round_trip'` to preserve ties in percentile-averaged scores.
- The task is anomaly scoring on naturally noisy DCASE audio. No paired clean targets exist and no acoustic reconstruction MSE or perceptual-quality finding is available here. The 3-second crop, selected 100 normal references, frozen IDMT denoisers, and different detectors make published full-clip DCASE scores non-comparable as official submissions.
- The normal-reference detectors and BEATs baseline are weak in several conditions, which limits what can be concluded from their performance. Four machine types are not four independent statistical replicates from a population, and DCASE 2025/2026 can share underlying data. The test labels are public; this is a benchmark evaluation under a predeclared protocol, not a private blinded prospective study.

## Submission decision

The fixed result does not support a positive claim that the three-stage PF denoiser or the proposed dual-view framework reliably improves anomaly detection. A comparative negative-results paper remains conceivable, but the currently tested detectors, single crop length, checkpoint-specific training differences and limited number of domains are not strong enough to recommend submission yet. An improved study would need stronger, independently validated anomaly detectors with waveform-compatible enhancement or a justified spectrogram-domain foundation model, additional held-out machine/session domains, and a fresh evaluation plan. Do not post-select favorable machine types or alter the gate to rescue this result.
