# External BLDC motor denoising pilot

The [Brushless DC Motor sound dataset for PdM](https://data.mendeley.com/datasets/j4yr5fmhv4/1) by Rommel Stiward Prieto Estacio is CC BY 4.0. Its [data article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10539630/) reports 43 files: motors M1 and M2 under healthy and propeller-fault conditions, healthy M3, and bearing-fault M4. Only M1 and M2 contain both healthy and fault conditions. These are small BLDC/propeller recordings, not industrial motors; M4 bearing fault remains confounded with motor identity. There are only two motors with both states, so this is an exploratory cross-dataset pilot, not evidence of generalization across a population of machines.

## Frozen denoising protocol

This dataset was not used to fit the existing single-scale PF checkpoint. Each original recording contributes its first three seconds, with stereo channels averaged to mono. All audio is resampled to 16 kHz before mixing, including the one 44.1 kHz recording, so the usable frequency content is limited to 8 kHz. For each recording, a workshop-noise file is selected from the previous IDMT **test** noise-file split (not from the PF training or validation noise files), with a seeded crop and one of five categories in a deterministic cycle. The same crop is mixed at -6, 0 and +6 dB, yielding 129 mixtures. A common gain prevents waveform clipping when needed. The mixture and corresponding reference are then resampled to 44.1 kHz and converted to the existing 128-band normalized log-Mel representation using the original IDMT normalization statistics. The references are real laboratory recordings, which may contain ambient sound; they are not verified anechoic ground truth. The test-noise files have been inspected in the previous research, so they are not new noise sources for final research claims.

Compare the frozen 3-step and 8-step PF outputs with each reference and the unprocessed mixture using normalized log-Mel MSE. Lower is better, and each mixture is scored separately; all three mixtures for a recording are correlated. Report condition, motor, SNR and noise-class breakdowns and distinguish recording-level findings from motor-level generalization. MSE is in a Mel space, not waveform SNR or audible quality. The IDMT CNN's good/broken/heavy-load labels do not match propeller/bearing defects, so it cannot be used as a validated condition detector on these clips. This pilot does not evaluate the condition-aware router or uncertainty decisions; those need a suitable separately trained detector, independently calibrated and evaluated using independent machines.

## Cross-motor condition-classification pilot

We separately trained a binary CNN with the existing classifier's three convolutional blocks and a new two-class head for healthy versus propeller fault. Training used M1's 14 reference recordings only. Four recordings at speed labels 1450 and 1850 (one per condition at each speed) formed validation; the other ten formed training. One clean reference per recording was used, taking the target from the +6 dB mixture and its recorded common gain. Adam, learning rate 0.001, 50 epochs and seeds 7, 42 and 123 were fixed in advance; validation macro-F1 and then validation loss selected each checkpoint. M2's 16 original recordings (eight per condition), or 48 noisy mixtures, were held out for classification tests. Each seed was evaluated on the same M2 clean targets, noisy inputs, and the already trained IDMT PF model's 3- and 8-step outputs. Four validation recordings and one training motor are too few for reliable model selection or calibration. The 16 test recordings come from one different motor, not 16 independent motors. Some workshop noise files recur between M1 and M2, although the classifier here was trained only on clean-reference M1 inputs. We used no M2 labels to train or select classifiers. The external data are an exploratory test and prior results and design choices were already known.

Run the GPU export and then train/evaluate the three classifiers (training itself does not need exported PF outputs):

```bash
sbatch machinery_denoising_experiments/second_dataset_bldc_external/export_motor2_gpu.slurm
python machinery_denoising_experiments/second_dataset_bldc_external/classification_pilot.py train
python machinery_denoising_experiments/second_dataset_bldc_external/classification_pilot.py evaluate
```

## Observed results

Slurm job 54694 evaluated all 129 mixtures. The unprocessed mean normalized log-Mel MSE was 0.980; fixed 3-step PF produced 1.036 and improved 54/129 mixtures, while fixed 8-step PF produced 1.214 and improved 48/129. At -6 dB the noisy/3-step/8-step means were 1.690/1.001/1.084; at 0 dB they were 0.857/1.010/1.189; and at +6 dB they were 0.393/1.098/1.368. The external recordings' 16 kHz bandwidth and different machinery domain affect this comparison; the original IDMT scaling is reused and these results do not identify why transfer failed.

For the clean-trained, cross-motor CNNs, across seeds 7/42/123 the M2 noisy-input accuracies were 81.25%/77.08%/77.08% and propeller-fault recalls were 66.67%/54.17%/54.17%. Fixed-3 and fixed-8 PF inputs both gave accuracies 54.17%/54.17%/52.08% and fault recalls 8.33%/8.33%/4.17%. Clean-reference accuracies were only 62.50%/50.00%/56.25%, so these CNNs already generalized poorly to M2 and cannot support strong fault-preservation claims. They share one architecture and one training motor; the three seeds are not independent machine replications.

The detailed tables and per-mixture results are under `results/` and `classification/`. The uncertainty layer was not calibrated or evaluated on this binary task: the existing IDMT calibrated class set is incompatible, and four validation recordings are insufficient for meaningful separate calibration at the original 90% target. No claims about adaptive-compute, uncertainty coverage, independent noise generalization, or full waveform restoration follow from this pilot.

Preparation can be reproduced from the repository root after fetching the publisher files:

```bash
python machinery_denoising_experiments/second_dataset_bldc_external/prepare.py
sbatch machinery_denoising_experiments/second_dataset_bldc_external/evaluate_gpu.slurm
```
