# Flow denoising publication study

This folder holds a follow-up comparative study and its supporting scripts. All outcomes are exploratory: the IDMT, BLDC, and MaFaulDa pilots and their test outcomes were inspected before this study. Do not describe them as fresh confirmatory tests or claim independent-machine generalization from one rig or one held-out motor.

## Folders

- `cross_domain/`: frozen-model export, three-stage reproduction check, and Slurm jobs.
- `diagnosis/`: common-input reconstruction, binary classifier, and fixed 50/50 noisy/denoised score-averaging analysis.
- `results/<dataset>/<method>/`: per-input arrays and reconstruction metrics; `analysis/` contains diagnostic decisions and summary tables.
- `logs/`: Slurm output.
- `ASSESSMENT.md`: decision record covering all candidate directions, dependencies and remaining evidence.

## Protocol

The three-stage IDMT checkpoint uses eight evaluations at each of three stages (24 model calls). Single-scale PF and adapted FlowSE use 24 steps each. An equal count of calls is not equal FLOPs or runtime because architectures and resolutions differ. Initialization, training schedules, parameters and noise paths differ; comparisons do not identify the causal effect of the pyramid. FlowSE uses a deterministic per-pair Gaussian seed 60000 + pair ID.

BLDC: evaluate the 48 existing M2 healthy/propeller mixtures, 16 original recordings, using the three frozen clean-trained M1 classifiers. M1 has very little training data, and M2 is one held-out motor. MaFaulDa: evaluate the 48 held-out-speed mixtures, 16 source recordings, using the existing three clean-trained and three noise-trained detectors. All are one physical rig. Reuse validation outputs for potential future development, but the analysis reports only test. These are synthetic workshop-noise mixtures; references may have ambient noise. Some noise categories differ by condition. See the two source dataset READMEs for full caveats and reuse terms.

Report MSE in the IDMT-normalized log-Mel space and classification accuracy, macro-F1, balanced accuracy, AUROC, fault recall, false-alarm rate and counts. The score-averaging control uses an unselected fixed 50/50 average of the same detector's raw probabilities from noisy and enhanced input, threshold 0.5. These probabilities are not calibrated. No labels, references or SNR are inputs to the detector. The fixed average is a baseline, not a demonstrated method. Three SNRs per recording and multiple classifier seeds are not independent machines. No waveform or perceptual-quality claim follows.

Reproduction check: new three-stage output must match the original saved 10 IDMT test outputs within declared floating-point tolerance. A mismatch stops the follow-up. From the repository root, on a CUDA Slurm cluster:

```bash
sbatch machinery_denoising_experiments/publication_study/cross_domain/run_gpu.slurm --dataset idmt_check --model three_stage_pf --steps 8
# Once that job succeeds:
sbatch machinery_denoising_experiments/publication_study/cross_domain/full_study.slurm
```

The full study requires ~96 GB host memory and a CUDA GPU. Check the six-hour wall time; partial result folders do not imply a complete run. `metrics.csv` is written only after a dataset/model export completes. Analysis requires all three model outputs for all selected test examples. Use an untouched benchmark and predeclared operating criteria before a confirmatory publication claim.

To reproduce the already-completed exploratory analysis of existing MaFaulDa eight-step single-scale PF and FlowSE caches (no GPU):

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/publication_study/diagnosis/analyze.py --dataset mafaulda --existing-mafaulda-eight-step
```

The output is `results/mafaulda/analysis_existing_eight_step/`. This is a separate eight-call comparison and does not include the original three-stage PF.

`diagnosis/normal_reference.py` provides a second, unsupervised normal-reference detector: cosine nearest-neighbor distance on concatenated per-band temporal mean and standard deviation of normalized log-Mels. The reference bank contains normal training recordings only, with clean and noise-augmented reference variants reported separately. Each variant is held fixed across all evaluated inputs; enhanced test features are not paired with enhanced reference banks, which can disadvantage them. This is a simple control, not a state-of-the-art detector. Report both mixture AUROC and AUROC after averaging each recording's three scores; neither measures variation across independent machines. Reference counts are 6 BLDC M1 healthy training recordings or 12 MaFaulDa normal development recordings. Training variants and test remain recording-disjoint. The two datasets' normal/reference conditions and detector training remain limited as described above.
