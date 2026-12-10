# Submitted Slurm jobs (2026-11-12)

| Purpose | Job ID | Dependency |
| --- | ---: | --- |
| Single-scale PF smoke check | 54315 | Completed successfully |
| FlowSE smoke check | 54316 | Completed successfully |
| Single-scale PF training, six-hour cap on gpuquick | 54327 | None |
| Single-scale PF test evaluation | 54328 | After successful 54327 |
| FlowSE training, six-hour cap on gpuquick | 54329 | None |
| FlowSE test evaluation | 54330 | After successful 54329 |
| Three-method comparison table | 54331 | After successful 54328 and 54330 |

The previous 24-hour gpucluster jobs 54317--54321 were canceled before training began. Training stops cleanly after about 5.5 hours if the planned epochs have not finished, allowing validation and checkpoint saving before the six-hour Slurm limit. Results must report the actual completed epochs.

The final table will be `results/comparison_summary.csv` after job 54331 completes. Both test evaluations save under this parent folder: `results/single_scale_pf/steps_24/` and `results/flowse/steps_24/`.
