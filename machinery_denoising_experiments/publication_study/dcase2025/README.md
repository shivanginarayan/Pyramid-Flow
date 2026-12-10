# External DCASE evaluation

See [the fixed protocol](protocol/PROTOCOL.md) for the exact evaluation, data selection, pretrained baseline, license, claim boundaries and exploratory decision gate. This is DCASE 2025 development data, not an official challenge entry or an untouched benchmark for the community.

- `data/archives/`: four original benchmark archives, checked against the official MD5 values. `data/raw/` holds extracted audio; `data/mels/` contains fixed three-second IDMT-normalized inputs. `data/manifest.csv` identifies all 1,200 selected recordings; `data/integrity.json` records archive, normalization and manifest hashes. The BEATs checkpoint is separately SHA-256 verified.
- `protocol/`: experimental protocol written before scoring these test recordings.
- `code/`: preprocessing, model exports, normal-only detectors, decision gate, BEATs baseline and Slurm jobs.
- `results/full/<model>/`: per-recording enhanced Mel predictions, measurements and run metadata. `results/analysis/` is produced only after all three complete. `results/beats_waveform/` is the separately evaluated pretrained waveform baseline. `results/smoke/` is not part of analysis.
- `logs/`: batch output. A Slurm job running or an incomplete predictions folder is not a result.

The original three-stage implementation is checked against ten saved IDMT predictions before this benchmark. Each model is smoke-tested on two inputs, then exported on the full manifest. The evaluator requires every file before scoring; the decision gate fails closed on an incomplete table. Source/target AUROC and pooled pAUC are calculated separately for each machine type. A first-three-seconds protocol and a 100-normal-file reference bank differ from official full-clip DCASE submissions, so published leaderboard figures are context rather than an apples-to-apples comparison. Cosine 1-NN and a diagonal Gaussian use method-matched references. The BEATs baseline uses the same 3-second waveform and reference files; it is not an enhanced-audio baseline. Record no machine-population confidence claims.

In the `pyramid` environment, from the repository root:

```bash
sbatch machinery_denoising_experiments/publication_study/dcase2025/code/prepare.slurm
# With the actual preparation job ID substituted:
sbatch --dependency=afterok:PREPARATION_JOB_ID machinery_denoising_experiments/publication_study/dcase2025/code/evaluate.slurm
sbatch --dependency=afterok:PREPARATION_JOB_ID machinery_denoising_experiments/publication_study/dcase2025/code/beats.slurm
```

Dataset: https://zenodo.org/records/15097779. Follow its CC BY-NC-SA 4.0 terms for data and derivatives. BEATs reference implementation and license are in the existing ASDKit clone; checkpoint hash is specified in the protocol. Pretraining data overlap with the public benchmark cannot be ruled out.
