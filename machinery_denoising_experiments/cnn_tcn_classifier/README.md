# Paper-inspired CNN–TCN classifier for IDMT

Source: Liu et al., “Acoustic fault diagnosis method for rotating machinery based on improved spectral subtraction and CNN-TCN model,” Measurement 256 (2025), 118482, doi:10.1016/j.measurement.2025.118482. See Table 1, Table 2 and Section 2.3. The implementation is our reconstruction, not verified author code or an exact reproduction of the full paper. A web search did not establish an official code release.

## From the paper

- Three Conv1D blocks: kernel 3, output channels 32, 64, 128, stride 1, padding 1, ReLU, and max pooling of 2.
- Two residual temporal blocks, each with two weight-normalized causal Conv1D layers, kernel 3; output channels 128 and 64 and dilation 1 and 2. Adaptive average pooling and a linear classifier follow.
- Dropout 0.5; Adam learning rate 0.0003; batch size 32; cross-entropy; up to 500 epochs; early stopping patience 10.

## Adaptations and assumptions

- The paper's *full* pipeline denoises waveforms and applies CEEMDAN before classification. Here we use existing 128-band normalized log-Mel spectrograms directly: Mel bands are the 128 input channels, and spectrogram frames are the time axis. No CEEMDAN is performed. This permits direct use of existing flow-model outputs, but changes the classifier's input and its relation to the authors' method. No waveform is inferred from Mel for this classifier.
- Our final linear layer has three IDMT operating-state labels (good, broken, heavy load) rather than the paper's five bearing conditions. Heavy load is an operating state and need not be a fault. The engine group and condition are confounded in this dataset.
- Residual block details not unambiguously fixed by the table use standard choices: left-only causal padding, dropout after each ReLU, a 1x1 residual projection when channels differ, and ReLU after residual addition. These are implementation choices, not author-code verified.
- Clean training uses 248 distinct original clips and 54 distinct validation clips. The existing CNN training code selects by validation macro-F1 with validation loss as a tie-breaker; this selection rule is our choice and has not been verified as the authors' procedure. No mixture is remixed, and the 159 held-out mixture IDs are not used for training or selection.
- The same frozen model is evaluated on clean, noisy, and precomputed flow outputs. Scores are mixture-level; the 159 mixtures come from only 55 clean source clips and are correlated. Physical-machine/session independence is not established. This is a supervised condition classifier, not an unsupervised anomaly detector.

The original paper reports approximately 0.176 million parameters for its classifier. Our model has 187,619 trainable parameters because of its different input channel and class counts and potentially other unverified implementation details.

## Run

From this folder: `sbatch run_gpu.slurm`. Logs are under `logs/`; model and training history are under `runs/clean_seed42/`; evaluation is under `results/clean_seed42/`. The job uses the original clean-trained protocol and does not train a new denoiser.

## Noisy-trained control

`sbatch train_noisy_gpu.slurm` trains the exact same architecture from scratch (seed 42), using the existing 711 noisy training pairs and 158 noisy validation pairs. Adam, learning rate 0.0003, batch size 32, up to 500 epochs, patience 10, and the validation selection rule match the clean-trained classifier. The model is then frozen and evaluated on the same 159 held-out IDs with clean, noisy, original three-stage PF, and adapted FlowSE inputs. The larger training set contains noise variants of shared sources; this is a change of training distribution and number of examples, not a sample-count-matched comparison.

Submitted job 55323 uses one GPU, 8 CPUs, 120 GB RAM and a two-hour limit on `gpuquick`, matching the successful resubmission of the clean-trained experiment. Logs: `logs/noisy_55323.*`. Checkpoint and history: `runs/noisy_seed42/`. Results: `results/noisy_seed42/summary.csv` and `predictions.csv`. The previous classifier and denoiser checkpoints are retained.

Job 55323 completed successfully in 2 minutes 52 seconds. Early stopping ended training at epoch 109 and selected epoch 99. Accuracy and macro-F1 were 1.000 on all four input types for the same 159 test IDs. `results/clean_vs_noisy_training.csv` compares the two frozen classifiers. This one-seed result shows no classification gain from denoising when this classifier is trained with representative noise on this synthetic split; it does not establish performance on independent motors or superiority over the paper's different dataset and pipeline.

## Three classifier seeds

`train_seeds_gpu.slurm` repeats clean-trained and noisy-trained classification for seeds 7 and 123; completed seed 42 runs are reused. Array job 55324 submits four new runs with at most two concurrent GPUs, each with the same two-hour, 8-CPU, 120-GB request. CNN–TCN architecture, training hyperparameters, source splits, noise mixtures and flow-model checkpoints are fixed. Only classifier initialization, training order and stochastic training operations change. This does not assess denoiser training-seed variability.

Each run saves in `runs/<clean|noisy>_seed<seed>/` and `results/<clean|noisy>_seed<seed>/`. Each frozen classifier is evaluated on the same 159 clean, noisy, original three-stage PF and FlowSE test inputs. Summary job 55327 depends on successful completion of the entire array and runs `summarize_seeds.py`. It writes individual results (`seed_results.csv`), mean and sample SD (`seed_summary.csv`), paired accuracy gains over noisy inputs (`seed_paired_gains.csv`) and actual training counts/epochs (`seed_training_metadata.csv`). SD describes classifier-seed variability, not uncertainty about independent machines or source clips.

All three-seed experiments and aggregation completed. Clean-trained accuracy (mean ± sample SD in percentage points) was 59.33 ± 7.58 for noisy inputs, 97.48 ± 0.63 for original three-stage PF, and 100.00 ± 0.00 for FlowSE. Noisy-trained accuracy was 100.00 ± 0.00 for noisy inputs, 99.79 ± 0.36 for PF, and 100.00 ± 0.00 for FlowSE. Both training protocols achieved 100% on clean references for all seeds. The zero SD values describe these three runs on this fixed test set, not guaranteed generalization.
