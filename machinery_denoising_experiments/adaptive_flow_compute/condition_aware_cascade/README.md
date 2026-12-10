# Condition-aware PF cascade

This exploratory experiment uses the existing single-scale PF model and frozen clean-trained condition CNN. It runs PF for three steps, classifies that output, and accepts it when the CNN's highest class probability meets a threshold. Otherwise, PF is restarted from the noisy input for eight steps and its output is classified. A rerun costs **11 PF calls**, not eight. Model confidence is a heuristic and is not assumed to be calibrated.

`experiment.py` chooses a threshold using the 158 validation mixtures. Candidates must match fixed-eight broken recall and be within 0.01 macro-F1 on that same validation set. Among them it selects the lowest average PF call count, and falls back to fixed eight if none uses fewer calls. A small validation set and the search across thresholds make these validation numbers optimistic. Labels and clean targets are used to select and evaluate the policy; the inference decision itself uses only the noisy input and the 3-step output's CNN probabilities. The previously inspected test split is explicitly **exploratory**; because it has influenced research decisions it is not an untouched final test set.

The frozen policy and cached-output summaries are saved in `../results/single_scale_pf/condition_aware_cascade/`. The cached comparison sums 3-step and, when needed, 8-step measured model runtimes; it does not include the classifier overhead. `live_benchmark.py` runs the model and CNN on the GPU for both the cascade and fixed-eight baseline and times both consistently. Its timer excludes audio frontend, tensor transfer, checkpoint loading and file I/O.

From the repository root:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/experiment.py
sbatch machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/benchmark_gpu.slurm
```

The cached exploratory test result is 4.11 calls and 87.72% broken recall for the cascade, versus 8 calls and 96.49% for fixed eight. It therefore does not satisfy the intended fault-recall goal on this test. The train/validation/test clips are not independent machines, condition is confounded with motor identity, and previous test results were already known. Independent machine/session data, genuinely held-out final testing, source-level uncertainty, and comparisons with noise-trained and independent detectors are needed for a publication-strength conclusion. The current policy is a confidence-based cascade and should not be described as a new flow model or as a confirmed improvement.

Slurm job 54688 completed the GPU timing on all 159 test mixtures: the cascade averaged 108.66 ms per clip and fixed eight averaged 210.21 ms, including the CNN on both paths. Both the selected paths and classifier outputs matched the cached results for all 159 clips. Timing excludes frontend, transfer, loading, and file IO, and is not an end-to-end deployment benchmark. Outputs are in `live_test_n159_summary.csv` and `live_test_n159_per_sample.csv` in the result directory.

## Exploratory robustness analysis

`robustness.py` freezes the same cascade decisions and classifies its outputs using the original clean-trained router CNN, a CNN trained on 711 noisy mixtures, and three existing CNNs each trained on one noisy variant per source (seeds 7, 42 and 123). These are different trained classifiers, but share the architecture, data sources, and selection procedure; they are not independent datasets or independent detector families. All use the same 159 mixtures. It also reports paired 95% percentile bootstrap intervals for cascade-minus-fixed-eight scores, resampling source clips within condition (2,000 draws by default). These intervals describe this source-clip sample only, not uncertainty across independent motors or sessions, and the analysis is exploratory because this test set has already informed development.

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/robustness.py
```

Results are under `../results/single_scale_pf/condition_aware_cascade/robustness/`. The cascade versus fixed-eight broken recall was 87.72% vs 96.49% for the router CNN, 96.49% vs 96.49% for the 711-noisy classifier, and respectively 96.49% vs 96.49%, 87.72% vs 89.47%, and 94.74% vs 91.23% for the three one-variant seed classifiers. The noisy-all classifier achieved 100% broken recall on the unprocessed noisy input, with 99.37% overall accuracy, so denoising is not shown to help that classifier on this set. Results vary with the downstream classifier, and this experiment does not establish generalization or a publication-ready improvement.

## Calibrated uncertainty

The separate `uncertainty.py` experiment splits validation source clips across route development, temperature fitting and prediction-set calibration. It returns `uncertain` when more than one condition remains plausible or none does, and reports both automatic decisions and referrals. Its conservative source-group calibration referred all 159 test mixtures, so it is not yet useful as an automatic diagnostic system. See [UNCERTAINTY.md](UNCERTAINTY.md) for the exact procedure, current results, inference API, source-recording audit, and independent-data requirements. This new cascade uses a separately selected route threshold and its results must not be attributed to the earlier cascade.
