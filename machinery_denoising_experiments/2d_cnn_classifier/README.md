# 2D CNN machinery-condition classifier

Clean classifier training uses **one original IDMT clip per recording**:
248 train and 54 validation clips. The original 55 test clips appear in the
existing 159 IDMT + DataSEC test mixtures. The same PF TorchAudio log-Mel
frontend and saved training-set normalization statistics are used. No new
mixtures are created and no split is changed.
Labels are `good`, `broken`, and `heavyload`; this is supervised condition
classification, not normal-only anomaly detection.

## Protocol

- Default: train on distinct original clean IDMT recordings, each once.
  Select the checkpoint by validation macro-F1, breaking ties with lower
  validation cross-entropy. Test data never select a checkpoint.
- Freeze that classifier and compare clean, noisy, PF-denoised, and requested
  baseline outputs on the **same complete test set**.
- The 159 evaluation examples retain PF's paired test set. Multiple SNR
  variants share a source recording and may have different common gains;
  confidence intervals should account for this grouping.
- Optional control: train another classifier on the existing noisy training
  tensors using `--train-input noisy`. Use a separate run directory.
- One-variant control: `--train-input noisy_one_per_source` selects one of the
  existing -6, 0, or +6 dB noisy WAVs per original source with a fixed seed.
  This gives 248 distinct training sources and 54 validation sources. The 55
  original test sources remain held out; evaluation still uses the same 159
  PF-compatible test pairs as the earlier runs. Selection happens once before
  training and is saved in `dataset_manifest.csv`, rather than changing each epoch.
  The full mixture manifest supplies all three SNR choices for every source;
  the PF-specific manifest omits 43 variants. No new mixtures are made.
- Input `[1,128,259]`; three convolution blocks (16/32/64 channels), global
  average pooling, and a three-class linear head. Cross-entropy and Adam.
- Fixed label order: `good`, `broken`, `heavyload`. Metrics are fractions,
  not percentages. Macro-F1 averages all three labels, with undefined F1 set
  to zero. Balanced accuracy averages recall over labels present in a group;
  absent-class recall is blank in CSV. Per-class supports are always included.

## Files and existing dependencies

All new code, checkpoints, exports, and reports default to this folder.
Original large datasets and PF weights are read in place, not copied:

- `../../finetune_data/idmt_datasec_pairs/pairs_manifest_pf.csv`
- `../../finetune_data/idmt_datasec_pairs/pairs_manifest.csv` and its existing
  noisy WAVs for the one-variant control
- `../../finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv` and tensors
- `../../datasets/idmt_isa_electric_engine/electric_engine_clean_split.csv`
  and the original clean WAVs
- `../../finetune_data/idmt_datasec_pairs/mel_normalization_stats.json`
- `../../audio_checkpoints_idmt_directmel_full/best.pt`
- `../../pyramid_flow_model/` and the repository's PF implementation

Existing absolute paths in manifests/CSVs must be accessible. Run `check` first
after moving the repository to another machine. Run commands below from this
folder, in the existing **pyramid** conda environment. No new package is needed
for the CNN beyond PyTorch, TorchAudio, and NumPy; waveform baseline loading uses the parent
`common.py` and its TorchAudio/Librosa/Pandas/SoundFile dependencies.

```bash
conda activate pyramid
cd ~/Pyramid-Flow/machinery_denoising_experiments/2d_cnn_classifier
python classifier.py check
python classifier.py train
```

Default training: 50 maximum epochs, patience 8, batch size 16, learning rate
0.001, seed 42. `--device auto` uses CUDA if available, otherwise CPU. Existing
runs are never overwritten: use a new `--run-dir` to retrain. A run contains
`config.json`, `dataset_manifest.csv`, `training_history.csv`, and `best.pt`.
The new clean run's `dataset_manifest.csv` contains 248 train and 54 validation
rows; its config records the original clean manifest and normalization hashes.
Training does not automatically launch PF or evaluate the test set.

Training prints the selected device, tensor-loading progress, batch progress,
and epoch timing. CPU threading defaults to two PyTorch threads to avoid excessive
threading overhead on shared nodes; adjust with `--cpu-threads` within your CPU
allocation. `--device cuda` fails immediately if no GPU is visible, rather than
silently using CPU. A conda environment alone does not allocate a GPU.

If an older run is silent, interrupt it with Ctrl+C before restarting the updated
script. Use a fresh `--run-dir` if the old run already saved an epoch/checkpoint:

```bash
python -u classifier.py train --cpu-threads 2 --run-dir runs/original_clean_seed42_retry
```

The TypedStorage deprecation warning is not a training failure. On a cluster,
request a GPU through its scheduler before using `--device cuda`.

To run the one-variant control with the same CNN and hyperparameters, submit
`sbatch train_noisy_one_per_source_gpu.slurm` from this folder. It trains a
separate `runs/noisy_one_per_source_seed42_job_<JOBID>` checkpoint and evaluates
it on the same 159 test pair IDs, writing
`all_existing_methods/summary.csv`. Compare that file with
`runs/noisy_seed42_job_49995/all_existing_methods/summary.csv` (711 noisy
training pairs) and `runs/original_clean_seed42_job_49988/all_existing_methods/summary.csv`
(248 clean training sources). The one-variant run also includes existing noisy
WAVs without PF tensors for some training sources; keep that provenance in mind
when interpreting differences. One seed measures this particular random
selection, not the variation across possible selections.

The three-seed follow-up (7, 42, 123), including its Slurm launcher, run
artifacts, and comparison tables, is in `seed_sensitivity/`.

### Slurm GPU training

On this cluster, submit from this folder instead of training directly on the
login node. If the old foreground process is still running, stop it with Ctrl+C.

```bash
cd ~/Pyramid-Flow/machinery_denoising_experiments/2d_cnn_classifier
sbatch train_gpu.slurm
```

The launcher requests one GPU on `gpucluster`, four CPU cores, 16 GB RAM, and
one hour. It activates `pyramid`, prints the actual GPU, and requires CUDA.
It preserves the existing training settings, data, and split. Each submission
uses `runs/original_clean_seed42_job_<JOBID>` so the old classifier checkpoint
trained on 711 paired entries remains intact.

```bash
squeue -u "$USER"
tail -f cnn_train_<JOBID>.out
cat cnn_train_<JOBID>.err
```

Replace `<JOBID>` with the number returned by `sbatch`. A pending job is waiting
for allocation, not training. Output/error files appear after the job starts.
For subsequent evaluation, pass `--run-dir runs/original_clean_seed42_job_<JOBID>` to
`classifier.py evaluate`. This training job does not launch the much larger PF
model or evaluate test data. Use `gpuquick` only with time limits allowed by the
cluster; those limits are not specified in the provided cluster overview.

## Export PF predictions and compare

### Evaluate PF with the newly trained classifier

From this folder, submit:

```bash
sbatch evaluate_pf_gpu.slurm runs/original_clean_seed42_job_<TRAIN_JOBID>
```

Pass the job number returned by the new `sbatch train_gpu.slurm`. The old
`runs/clean_seed42_job_49976` used repeated paired clean targets and is kept
only as a historical result. The evaluation job requests
one GPU, eight CPUs, 96 GB host RAM, and eight hours for the larger PF export.
First it exports all 159 existing test mixtures using the saved PF checkpoint;
then it classifies clean, noisy, and PF features with the same frozen CNN.
The export and classification run in separate processes to release PF memory.
Do not run multiple exports into `pf_predictions` simultaneously.

```bash
squeue -u "$USER"
tail -f cnn_pf_eval_<JOBID>.out
```

Replace `<JOBID>` with the new evaluation job number. The final log prints
the three methods' scores and PF-minus-noisy changes in percentage points.
Reports are saved under
`runs/original_clean_seed42_job_<TRAIN_JOBID>/pf_job_<EVAL_JOBID>/`.
The job does not assume PF will improve classification; negative changes are
reported as such. The run-directory argument is required to prevent an
accidental comparison using the earlier classifier.

### Separate export and evaluation commands

The earlier PF evaluator saved only ten prediction tensors even though it
scored all 159 pairs. The scores alone cannot be classified. Export all test
predictions from the existing checkpoint (CUDA required):

```bash
python export_pf.py
python classifier.py evaluate --run-dir runs/original_clean_seed42_job_<TRAIN_JOBID> \
  --pf-dir pf_predictions
```

The exporter uses the same pack-first pyramid, fixed `machinery audio` text,
bf16 model, connected three-stage inference, and eight Euler steps per stage
as `training/eval_idmt_directmel_test.py`. It never uses clean references as
model input. It saves both references alongside predictions for identity
checks. Export is resumable when its configuration and checkpoint metadata
match. Existing mixtures and PF weights are unchanged.

To include all previously evaluated baselines:

```bash
python classifier.py evaluate --run-dir runs/original_clean_seed42_job_<TRAIN_JOBID> \
  --pf-dir pf_predictions \
  --evaluation-name all_methods \
  --baseline spectral_subtraction=../../results_machinery_audio/01_spectral_subtraction/results.csv \
  --baseline iterative_wiener=../../results_machinery_audio/02_iterative_wiener/results.csv \
  --baseline cnn_denoiser=../../results_machinery_audio/03_autoencoder/results.csv \
  --baseline paper_autoencoder=../../results_machinery_audio/03b_paper_autoencoder/results.csv
```

Saved normalized Mel outputs are preferred. The paper-style autoencoder has
waveform-only outputs, so those saved WAVs pass through the existing shared
evaluation frontend. Quantization/clipping in saved WAVs can differ from the
in-memory signals used for the earlier denoising MSE; these classifier results
describe the saved WAV outputs. No fresh noise is synthesized.

Methods are explicitly requested; without `--pf-dir` or `--baseline`, only
clean/noisy controls are evaluated. Any requested method missing a test pair
causes an error, never a partial comparison. Baselines are mapped by `pair_id`
or noisy path. Legacy `sample_id` mapping is checked against state, noise class,
SNR, and noisy-reference MSE. PF files must match the stored clean/noisy tensors.

Reports, under `runs/original_clean_seed42_job_<TRAIN_JOBID>/<evaluation-name>/`:

- `summary.csv`: accuracy, macro-F1, balanced accuracy, class recalls/supports.
- `predictions.csv`: pair IDs, true/predicted labels, probabilities, SNR/noise.
- `confusion_matrices.json`: rows = true labels; columns = predictions.
- `by_snr_db.csv`, `by_noise_class.csv`: grouped metrics.
- `provenance.json`: checkpoint, manifests, requested methods, test IDs.

Optional noise-trained control:

```bash
sbatch train_noisy_gpu.slurm
```

This uses the **same 2D CNN architecture, seed, optimizer, learning rate, batch
size, epoch limit, validation rule, and 159 test pair IDs** as the clean-trained
run. It trains on the 711 existing noisy training pairs and validates on the
158 existing noisy validation pairs. Those pairs contain multiple SNR levels
for some original recordings; no new mixtures are made. After training, the
job evaluates clean, noisy, PF, and all four saved denoising baselines with the
new frozen classifier. Its results are under
`runs/noisy_seed42_job_<JOBID>/all_existing_methods/summary.csv`.

Compare this with
`runs/original_clean_seed42_job_49988/all_existing_methods/summary.csv`.
The training exposures differ by design: 711 noisy variants versus 248 unique
clean clips. The new control asks whether noise-aware classifier training can
match the benefit of PF preprocessing; it does not isolate a single causal
effect of data quantity versus denoising.

## Research limitations

Source-path overlap across splits is rejected. This does not establish
independence of parent recording sessions or physical machines. The current
manifest associates conditions with different engine identifiers; investigate
that confound before claiming generalization to unseen machines. Heavy load
is an operating-condition label and is not automatically a fault.

The existing PF training included all three conditions. This experiment must
not be described as an entirely normal-only anomaly-detection system.

## Verification

```bash
python -m unittest discover -s . -p 'test_*.py' -v
```
