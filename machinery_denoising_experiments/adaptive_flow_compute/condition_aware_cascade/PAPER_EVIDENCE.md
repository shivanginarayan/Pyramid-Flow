# Compute-matched and uncertainty ablations

All figures below are exploratory: IDMT test results were viewed during prior development, several mixtures share each three-second clip, all clips share three underlying long recordings, and each condition corresponds to a different motor group. These data do not measure generalization to independent machines.

## Matched-compute controls

The original validation-selected cascade (threshold 0.970298) is evaluated on the same 159 test mixtures. It always completes three PF steps; uncertain inputs are recomputed with eight more, for a cost of 11 calls. The fixed and random methods run once. The random allocation chooses exactly 35 of 159 inputs to receive eight steps, the remainder receiving three, for about the same average number of calls as the cascade. It is repeated 2,000 times with seed 42. The random assignment depends on no label or target.

| Method | Average calls | Mean normalized Mel MSE | CNN accuracy | Broken recall |
| --- | ---: | ---: | ---: | ---: |
| Fixed 3 | 3.00 | 0.3591 | 88.68% | 80.70% |
| Fixed 4 | 4.00 | 0.3892 | 91.19% | 92.98% |
| Random 3 or 8, mean over allocations | 4.10 | 0.3673 | 90.08% | 84.22% |
| Confidence cascade | 4.11 | 0.3600 | 92.45% | 87.72% |
| Fixed 8 | 8.00 | 0.3964 | 94.97% | 96.49% |

The cascade exceeds the average random-allocation accuracy on this inspected test set, but fixed four uses slightly fewer calls and obtains better broken recall. These numbers do not establish that the cascade is preferable across tasks. The 2.5th and 97.5th percentiles in `random_summary.csv` describe variability caused by random assignment of budgets to this fixed set; they are **not** confidence intervals over recordings, machines or new datasets. Cached model timings exclude the CNN/router. The separately measured GPU cascade benchmark includes CNN overhead.

## Uncertainty ablation

The separately developed uncertainty experiment uses the same three source-clip partitions for routing development, temperature fitting and calibration. We also fit and calibrate a fixed-eight baseline using the same temperature and calibration partitions. With the chosen alpha of 0.1, both uncertainty methods refer all 159 mixtures; automatic accuracy is undefined. Fixed eight without uncertainty made 151/159 correct automatic predictions and the separate cascade without uncertainty made 145/159. The two cascades in this section and the previous table have different validation-selected routing thresholds and must not be treated as the same policy.

| Method | Automatic predictions | Referred | Correct automatic predictions |
| --- | ---: | ---: | ---: |
| Fixed eight, forced label | 159 | 0 | 151 |
| Fixed eight + uncertainty | 0 | 159 | 0 |
| Separate cascade, forced label | 159 | 0 | 145 |
| Separate cascade + uncertainty | 0 | 159 | 0 |

The base checkpoints were selected using the original validation set. Because the small calibration set shares long recordings and motors with the test set, there is no valid new-machine coverage claim. Do not equate referred cases with correct decisions.

## Reproduce

From the repository root in the `pyramid` environment, after the original adaptive results exist:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/matched_budget_analysis.py
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_cascade/uncertainty_ablation.py
```

Tables and allocation details are in `../results/single_scale_pf/condition_aware_cascade/matched_budget/` and `../results/single_scale_pf/condition_aware_cascade/uncertainty/ablation_test_summary.csv`. A stronger follow-up needs disjoint machines or independent recording sessions, clean/reference and noise-only data, matched fixed/random policies, fresh calibration and a final held-out evaluation; current results support a cautious feasibility study rather than a proven adaptive diagnosis system.

## External-rig follow-up

The MaFaulDa speed-held-out pilot is documented in `../../third_dataset_mafaulda/README.md`. Its microphone references and synthetic DataSEC mixtures produce a distinct dataset from IDMT, but all conditions use the same physical rig. The 16 held-out source recordings yield 48 mixtures. Mean noisy, three-step PF, four-step PF and eight-step PF log-Mel MSE were 1.120, 1.781, 1.531 and 1.496. With each of three clean-trained binary classifiers, all PF outputs were classified as normal, so misalignment recall was 0/24 on each run. The prediction-set cascade referred 47/48 mixtures in each of the six clean- and noisy-trained classifier runs, including all 24 misalignment mixtures. These are negative results; they do not establish a helpful fault-preservation or selective-prediction framework. Report full class-level outcomes because the clean-trained CNN classified almost every noisy mixture as faulty and thus obtained high noisy-input recall alongside many false alarms.
