# Input-adaptive inference budget on IDMT/DataSEC

This experiment reuses the existing trained **single-scale PF** and **adapted FlowSE** checkpoints. It does not train a new denoiser or remix audio. Both models are single continuous flows, so their Euler step counts can be changed directly. The original three-stage PF is not included in this first study: changing its total step count also requires a separate choice of how to allocate steps across its three stages.

The stored noisy/clean normalized log-Mel pairs contain 158 validation and 159 held-out test mixtures. `evaluate_budgets.py` evaluates both models independently at 1, 2, 3, 4, 8, 12, and 24 steps, saving each output and its MSE. The first grid job evaluates 4/8/12/24, and the follow-up job evaluates 1/2/3; results are merged. FlowSE uses the same initial Gaussian for a given pair across budgets. Its trajectory is restarted for each budget; **the budget is selected before inference**, so the deployed path only runs the chosen budget once. The 24-step result is the prior local comparison setting.

`select_budget.py` computes ten inexpensive summary features from the *noisy input Mel only*. On validation pairs, it labels each clip with the cheapest budget whose MSE is within 5% of that clip's best evaluated budget. A seven-neighbor classifier learns to predict that budget from noisy-input features. The policy is frozen before it is applied to test inputs. Test clean targets are used only to score the resulting outputs. A test-oracle row is reported strictly as a retrospective bound; it is not a deployable result.

The summary compares the adaptive choice with every fixed budget on mean model calls, denoised MSE, count improved, measured inference time, and the accuracy/macro-F1 of the **same frozen clean-trained CNN**. A valid computation-saving claim requires the adaptive policy to beat the 24-step quality/time tradeoff and preferably outperform the closest fixed-budget control. No gain is assumed in advance. Per-budget times include the denoiser call and exclude checkpoint loading, file I/O, and policy feature extraction. Results are specific to the existing IDMT mixtures and source split.

From the repository root, submit each job separately:

```bash
mkdir -p machinery_denoising_experiments/adaptive_flow_compute/results
cd machinery_denoising_experiments/adaptive_flow_compute/pf
sbatch run_gpu.slurm
cd ../flowse
sbatch run_gpu.slurm
# After both grid jobs finish, run each matching early-budget job:
sbatch run_early_gpu.slurm
cd ../pf
sbatch run_early_gpu.slurm
```

Outputs are under `results/<model>/`: `validation/budget_results.csv`, `test/budget_results.csv`, `summary.csv`, `adaptive_per_sample.csv`, `policy_metadata.json`, and saved Mel arrays for each step count. The logs are under `results/`.

## Observed test results (159 mixtures)

| Model | Budget | Mean calls | Mean model time/clip | Normalized log-Mel MSE | Clean-trained CNN accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-scale PF | Fixed 3 | 3.00 | 78.9 ms | **0.3591** | 88.68% |
| Single-scale PF | Fixed 8 | 8.00 | 210.0 ms | 0.3964 | **94.97%** |
| Single-scale PF | Fixed 24 | 24.00 | 628.1 ms | 0.4144 | 94.34% |
| Single-scale PF | Adaptive | 2.31 | 61.2 ms | 0.3651 | 86.79% |
| FlowSE | Fixed 2 | 2.00 | 34.5 ms | 0.1041 | 99.37% |
| FlowSE | Fixed 3 | 3.00 | 51.1 ms | **0.1011** | 99.37% |
| FlowSE | Fixed 24 | 24.00 | 398.8 ms | 0.1161 | 99.37% |
| FlowSE | Adaptive | 2.02 | 34.8 ms | 0.1039 | 99.37% |

All seven fixed budgets and both adaptive policies improved all 159 mixtures over noisy-input MSE. The table highlights a **negative result for the adaptive policy**: it does not beat the best fixed budget on the joint quality/classification/time tradeoff. In particular, fixed 3-step FlowSE has lower MSE than adaptive FlowSE with unchanged CNN accuracy, although adaptive FlowSE uses about one fewer step. For single-scale PF, fixed 3 has lower MSE and better CNN accuracy than adaptive PF, at a modestly higher runtime; fixed 8 gives the highest tested CNN accuracy. These are findings for the current checkpoints and synthetic mixtures, not a general property of flow models. Do not present this policy as a successful framework contribution without further evidence.

## Condition-aware PF router

`condition_aware_pf.py` adds a separate, **condition-aware budget-routing** experiment for the existing single-scale PF checkpoint. Its deployment input is the noisy normalized log-Mel spectrogram. The router uses its simple spectral statistics and the three probabilities of the existing frozen clean-trained condition CNN. A random forest predicts the diagnostic benefit of each PF budget while applying an explicit step-cost penalty. It then runs the chosen fixed-budget PF inference once. It is **not** an early exit from one continuous trajectory: the saved 1/2/3/4/8/12/24-step outputs are independent Euler schedules.

The router uses the 158 validation mixtures and their condition labels for training and selection. Five-fold cross-validation groups all noise variants of each clean validation clip together. Tree leaf size and step penalty are chosen using only these out-of-source validation predictions. The held-out 159 test labels and clean targets are used only to report the final results. The denoiser and condition CNN are not retrained. Run from the repository root with the `pyramid` environment after the fixed-budget cache is complete:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/adaptive_flow_compute/condition_aware_pf.py
```

The script writes `results/single_scale_pf/condition_aware/{summary.csv,validation_cv.csv,test_choices.csv,metadata.json}`. Its timing adds a measured CPU cost for noisy-input feature extraction, the frozen CNN forward pass, and forest routing to each clip's previously measured GPU PF inference time. It excludes loading the Mel tensor and writing files; the sum is an estimated serial time rather than an end-to-end GPU deployment benchmark.

On the current test set, this router selected **8.21 steps** on average, with **0.3812 MSE**, **93.71% CNN accuracy**, **91.23% broken recall**, and **225.8 ms estimated serial time** per clip. Fixed 8 steps gave **0.3964 MSE**, **94.97% accuracy**, **96.49% broken recall**, and **210.0 ms PF time**. Thus the router improved MSE but **did not improve the diagnostic accuracy/time tradeoff**. This is a completed negative experiment, not evidence for an effective condition-aware framework. A future method should be designed and selected using validation data only, then tested on independent motors before making such a claim.
