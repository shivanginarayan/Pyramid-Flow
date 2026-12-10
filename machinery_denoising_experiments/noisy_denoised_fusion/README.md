# Noisy–denoised fusion pilot

This small exploratory framework keeps the existing single-scale PF or adapted FlowSE and the same frozen clean-trained condition CNN. For each input it classifies both the original noisy log-Mel and the eight-step denoised log-Mel. A small multinomial logistic-regression head receives the two sets of three CNN probabilities and four simple summaries of their spectrogram difference (mean, standard deviation, mean absolute difference and 90th percentile absolute difference). The head returns one of `good`, `broken` and `heavyload`. The difference can contain both noise and machine information; it is not treated as a fault estimate. The denoiser is applied to every input, so this is not a computation-saving method. It uses no new mixture generation, no clean reference, true SNR, or label at inference. No waveform output is generated.

## Training and controls

The pre-existing denoiser outputs only covered validation and test. Instead of training the head on denoiser outputs from sources used to train those denoisers, this pilot divides the 54 validation source clips into roughly two-thirds head-fit and one-third head-holdout groups, stratified by condition. No source clip crosses those groups; its noise variants always stay together, and each source receives equal total training weight. This split is repeated using seeds 7, 42 and 123. The logistic model, scaler and regularization are fixed in advance, and the held-out validation group is for reporting, not tuning. Both the upstream denoiser and CNN previously used validation in their checkpoint selection, so these validation subsets are not fully independent of all model development. The IDMT test was also repeatedly inspected in earlier work. The results are exploratory, not an untouched test or evidence of new-machine performance.

Controls use the same frozen clean-trained CNN on (1) noisy inputs alone, (2) denoised inputs alone, (3) the mean of the two probability vectors, and (4) a logistic head using only the six probabilities without difference features. An additional control uses the existing CNN trained on all 711 noisy training mixtures, on noisy inputs. These models use the same CNN architecture but different classifier training inputs; the extra noise-trained control is not an independently collected dataset. Both denoisers use exactly the same eight-step cached predictions and identical IDs; the FlowSE checkpoint was adapted to IDMT and initialized from scratch. A fusion head is fitted separately per denoiser and seed.

## External check

The existing Ottawa test is also scored with frozen IDMT-fitted heads and CNNs. Its labels and fault types do not match the IDMT three-class task; `broken` is mapped to `fault`, and `good/heavyload` to `normal` as an approximate proxy only. The Ottawa set is already inspected, one motor corresponds to each condition, the original test noises were reused, and the reference laboratory recordings may contain ambient noise. The per-mixture test contains 168 fault and 24 normal mixtures from 64 recordings, with three correlated noise levels per source, so balanced accuracy, fault recall and false alarms should be considered along with raw accuracy. Neither the IDMT nor Ottawa evaluation establishes generalization across independent motors with the same condition labels.

Run from the repository root after the prior denoising exports are available:

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/noisy_denoised_fusion/experiment.py --model single_scale_pf
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/noisy_denoised_fusion/experiment.py --model flowse
```

Outputs are in `results/<model>/`: `summary.csv`, per-mixture `decisions.csv`, the three fitted heads and `protocol.json` recording the exact split and source IDs. The saved heads require the corresponding upstream classifier, denoiser and preprocessing; `inference.py` can load them together in a CUDA environment, but this is a research prototype rather than a deployed model. Since this evaluates both branches for every input, cached model timing cannot establish end-to-end latency. Feature fusion has prior art, and these experiments do not establish novelty, safety or a publishable improvement. A stronger follow-up needs enough independent machines/conditions to split model training, fusion training, selection and final testing by motor or session, with independent noise recordings and multiple seeds.

## Inference on a prepared pair

`inference.py` runs the frozen CNN and saved head on a precomputed noisy/denoised pair, both finite 128-by-259 normalized log-Mel numpy arrays. For precomputed inputs the caller supplies preprocessing and the named frozen denoiser; the script does not accept a clean target. Alternatively, on a CUDA GPU, pass `--waveform path/to/noisy.wav --pair-id N` to run the IDMT waveform frontend, selected eight-step denoiser, CNN and fusion head directly. The three-second clip is padded or truncated, resampled to 44.1 kHz and normalized using IDMT statistics. For FlowSE, `pair-id` makes the Gaussian starting sample reproducible; it is not a condition label.

```bash
NUMBA_DISABLE_JIT=1 PYTHONPATH=. python machinery_denoising_experiments/noisy_denoised_fusion/inference.py --model flowse --seed 42 --noisy-mel path/to/noisy.npy --denoised-mel path/to/denoised.npy
```

The returned head probabilities are raw model outputs and are not calibrated or validated confidence estimates. The seed refers to the validation-source split, not an independent denoiser/CNN training run.

## Observed exploratory results

For seed 42 on the 159 IDMT test mixtures, FlowSE denoised-only accuracy was 99.37%, and the difference-feature fusion scored 98.74%. Single-scale PF denoised-only scored 94.97% and difference-feature fusion scored 93.08%. The noise-trained CNN on the noisy input scored 99.37%. On Ottawa, all FlowSE fusion heads detected 0/168 faults at all three split seeds; the PF fusion heads detected 0 or 1/168. These are crude IDMT-to-Ottawa label proxies and must be read with their high class imbalance and machine/condition confounding. The fusion head did not beat the denoised-only control on IDMT in any of the three tested split seeds and did not solve Ottawa transfer. Validation-source splits and all saved IDMT head predictions were independently checked, and the precomputed-Mel inference API was checked against saved decisions for both denoisers. Slurm job 54740 also checked the raw-WAV-to-prediction path for one cached test clip per denoiser; both predictions matched. This pilot does not demonstrate a general fault-preserving or publication-ready advantage.
