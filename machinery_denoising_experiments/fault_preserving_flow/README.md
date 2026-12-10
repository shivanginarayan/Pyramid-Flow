# Fault-preserving flow experiment

This is an exploratory feasibility study, not a claim that the method is new or publication-ready. Task-aware enhancement and classifier-guided denoising already exist; see, for example, TASE (doi:10.3390/app12041974). The proposed change tests whether an extra condition-classification signal helps our machinery denoisers. The IDMT test and both earlier models have been studied before this experiment; the test is not an untouched confirmatory set. IDMT clips from each condition come from different motor groups, so the classifier can exploit machine identity. The guidance model and evaluation CNNs share training recordings; source clips and noise are separated between train/validation/test but recording sessions and machines are not independent.

## Controlled arms

For **each** existing adapted FlowSE and single-scale PF, copy its already IDMT-fine-tuned checkpoint into memory and continue from it in two matched arms:

- `flow_only`: original flow-matching loss plus zero times the classifier loss.
- `fault_guided`: original flow-matching loss plus `0.02 ×` cross-entropy of a frozen clean-trained condition CNN on a one-step endpoint estimate.

The same 711 training pairs, 158 validation pairs, model initialization, random seed 42, three-epoch maximum, batch size 1 with gradient accumulation over 3, AdamW, and validation flow-loss checkpoint rule are used within each model's two arms. These are continuations from the existing IDMT checkpoint, not retraining from the original pretrained video PF or the official speech FlowSE checkpoint. The auxiliary weight 0.02 and learning rates (FlowSE 1e-5, PF 1e-6) are initial design choices fixed before seeing results, not established optima. They are not matched across the different architectures, so comparisons that isolate the loss are **within** each model. The independent arms both compute the classifier forward pass; its parameters are always frozen. A smoke check verifies that the classifier loss has a nonzero gradient into the flow prediction. Any partial epoch caused by the Slurm wall-time budget is saved and explicitly reported; compare only matching training budgets for claims about the loss.

In FlowSE, the training sample interpolates between Gaussian noise and the clean Mel; velocity predicts clean minus noise. The one-step endpoint estimate is `x_t + (1-t)*velocity`. For PF, the existing single-scale interpolation connects the noisy Mel to the clean Mel and predicts noisy minus clean; the estimate is `x_t - sigma*velocity`. Pixel unshuffle packing is reversed before classification. These estimates are training-time surrogates, not full denoising trajectories. The frozen CNN's predicted probabilities are not trusted as a safety signal and it can be gamed; at inference each checkpoint runs the same standard eight-step sampler used in the prior budget evaluation. This is a classifier-guided loss, not a new flow architecture.

Checkpoint selection uses only seeded validation **flow MSE**, not test scores or the guidance classifier's test accuracy. No model hyperparameter is selected using test. The existing starting checkpoint is included as an additional, already inspected control. Evaluation includes normalized log-Mel MSE and sample-level improvement; the classifier that supplied gradients; a separately trained noisy-input CNN with the same architecture; and a different detector: cosine 1-nearest-neighbor distance from 161 distinct normal training-source log-Mels, with threshold at the 95th percentile of normal validation scores for each input. The 1-NN detector is our simple log-Mel baseline, not the released ASDKit raw-spectrogram recipe; CNNs are not independent architectures, and neither the nearest-neighbor detector nor CNNs provide independent machines. Good and heavy load are normal for the binary anomaly score. All 159 test mixtures and all 158 validation mixtures are evaluated, unless explicitly marked smoke. Noise variants from one clean source are correlated; mixture-level AUROC and accuracy are exploratory, not independent machine-level estimates.

## Jobs and output

From the repository root in the `pyramid` environment:

```bash
sbatch machinery_denoising_experiments/fault_preserving_flow/train_gpu.slurm --smoke
sbatch machinery_denoising_experiments/fault_preserving_flow/export_gpu.slurm --smoke
sbatch machinery_denoising_experiments/fault_preserving_flow/train_gpu.slurm
# After both training-array tasks finish:
sbatch machinery_denoising_experiments/fault_preserving_flow/export_gpu.slurm

sbatch machinery_denoising_experiments/fault_preserving_flow/train_pf_gpu.slurm --smoke
sbatch machinery_denoising_experiments/fault_preserving_flow/export_pf_gpu.slurm --smoke
sbatch machinery_denoising_experiments/fault_preserving_flow/train_pf_gpu.slurm
# After both training-array tasks finish:
sbatch machinery_denoising_experiments/fault_preserving_flow/export_pf_gpu.slurm
```

FlowSE checkpoints and output Mels are in `runs/`, PF in `runs_pf/`; summaries are `results/summary.csv` and `results_pf/summary.csv`. Each checkpoint and its history records initialization, epoch, loss weight and any interrupted epoch. Slurm scripts request at most six hours, stop training before the deadline, and select the best validation checkpoint. The timing of checkpoint writes and validation must fit in the reserved buffer; the timeout is not a guarantee if storage stalls. No new mixtures are generated. A fresh dataset with comparable fault classes across independent motors, fixed before viewing results, remains required to assess generalization. The Ottawa cross-dataset proxy has different label semantics and cannot establish fault-preserving performance by simply mapping it to IDMT classes.

## Exploratory Ottawa check

After both IDMT comparisons, the four frozen continuation checkpoints will also be evaluated on the previously constructed 192 Ottawa mixtures in `selective_denoising/ottawa_frozen_test`. This was planned after earlier Ottawa results were known; it is an exploratory cross-dataset stress test, not a fresh untouched final test. Source audio, mixture construction, and limitations are documented in that folder. The starting models' existing output caches are reused; continuations use the same input and per-mixture FlowSE random seed. No Ottawa sample, label, or reference is used to train, select checkpoints, choose weights, or calibrate a threshold. The clean-reference 1-NN detector is calibrated separately for each method on normal **IDMT validation** examples only and then transferred without recalibration. Both IDMT CNNs use the rough mapping `broken` = fault, `good/heavyload` = normal. Ottawa's labels do not exactly match IDMT and the detector is not validated for Ottawa fault types. All results will be reported, including per-condition failures, without tuning on them. One motor per condition and shared noise crops prevent independent-motor or unseen-noise claims.

## Preliminary IDMT FlowSE result

The matched arms both completed three epochs; the validation flow-loss rule selected epoch 1 for both. On 159 previously studied IDMT test mixtures, flow-only versus fault-guided normalized log-Mel MSE was 0.09058 versus 0.09413. The guiding clean CNN's accuracy was 93.08% versus 100.00%, with broken recall 48/57 versus 57/57. The separately trained noisy CNN scored 99.37% versus 100.00%. The 1-NN detector had mixture AUROC 1.000 for both, but 8 versus 15 false alarms on 102 normal mixtures at their separately validation-selected cutoffs. The starting FlowSE checkpoint scored 99.37% on the guiding CNN, so the gain over that earlier model is just one mixture; the 6.92-point gain is against the matched continuation, which had lower reconstruction MSE but worse guiding-CNN accuracy.

A paired 2,000-draw source-clip bootstrap (stratified by operating condition) gives a 3.80 to 10.13 percentage-point interval for guided-minus-flow-only guiding-CNN accuracy and -9.43 to 0.00 points for 1-NN accuracy. These are conditional on the 55 held-out source clips from the same engine groups, not a confidence interval across machines, and the test has already been inspected. Results do not establish improvement for a new machine or guarantee that no fault is removed. `results/summary.csv`, `decisions.csv`, `subgroups.csv`, and `paired_source_bootstrap.csv` contain the detailed results.

## Continuation-seed checks

Additional matched FlowSE arms for seeds 7 and 123 are queued after the current cross-dataset evaluation. These change the continuation RNG only: all three seeds start from the same previously IDMT-fine-tuned FlowSE checkpoint and use the same classifier and splits, so they are not independent pretraining runs or new machines. `train_seeds_gpu.slurm` and `eval_seeds_gpu.slurm` also accept `single_scale_pf`, and write separate `runs_seed_*`, `runs_pf_seed_*`, `results_seed_*`, and `results_pf_seed_*` folders. Model selection and validation remain unchanged for each seed.

## Preliminary IDMT single-scale PF result

Both matched PF arms completed three epochs and selected epoch 3 using validation flow loss. On the same 159 exploratory test mixtures, flow-only versus fault-guided normalized log-Mel MSE was 0.39773 versus 0.39913. Guiding-CNN accuracy was 89.94% versus 91.82%, with broken recall 49/57 versus 52/57. The independently trained noisy CNN scored 98.11% for both. The 1-NN detector had mixture AUROC 0.99948 versus 0.99966 and 7 false alarms for both. The starting PF model achieved 94.97% guiding-CNN accuracy, higher than either continuation. A paired 2,000-draw source-clip bootstrap gave a -0.63 to +4.55 percentage-point interval for guided-minus-flow-only guiding-CNN accuracy. This interval is conditional on these held-out clips, not independent machines, and the test was previously inspected. See `results_pf/` for per-mixture results, subgroup summaries and bootstrap details.

### Ottawa exploratory result

The frozen IDMT-trained guiding CNN mapped 0/168 Ottawa fault mixtures to broken for both flow-only and fault-guided continuation outputs, for both FlowSE and PF. Balanced accuracy was 50% and false alarms were 0/24 on all four outputs. On noisy input the same CNN detected 141/168 faults, with 20/24 false alarms (balanced accuracy 50.30%). The separately trained noisy CNN also had balanced accuracy close to 50% on these outputs. The independent 1-NN detector's mixture AUROC was 0.551/0.536 for flow-only/guided FlowSE and 0.606/0.605 for flow-only/guided PF. IDMT-trained detector labels and Ottawa fault types are not equivalent, and one motor corresponds to each condition, so this is a distribution-shift stress test rather than a controlled target-domain diagnosis study. It does not establish that the denoiser alone caused the detector failure. Detailed method, score and per-mixture results are in `results_ottawa/`.

### Repeat-seed jobs

The additional FlowSE continuation-seed runs (7 and 123) and their evaluations/aggregate are queued after the initial experiment. A single serial GPU job is queued to train, evaluate and summarize both extra PF seeds. All seeds retain the same starting IDMT checkpoint, guide and split. The SLURM submission limit prevents more simultaneous jobs; serial scheduling respects that limit. Check the job logs and `results_seed_summary/` and `results_pf_seed_summary/` after completion; do not interpret a queued job as a result.
