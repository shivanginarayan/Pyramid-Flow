from pathlib import Path
import json

import pandas as pd
import torch
import torchaudio


repo = Path.home() / "Pyramid-Flow"

manifest_path = (
    repo
    / "finetune_data/idmt_datasec_pairs"
    / "pairs_manifest_pf.csv"
)

stats_path = (
    repo
    / "finetune_data/idmt_datasec_pairs"
    / "mel_normalization_stats.json"
)

output_root = (
    repo
    / "finetune_data/idmt_datasec_mel_pairs"
)

output_root.mkdir(
    parents=True,
    exist_ok=True,
)


with stats_path.open() as f:
    stats = json.load(f)

mean = float(stats["global_mean"])
std = float(stats["global_std"])

sample_rate = 44100
n_fft = 2048
hop_length = 512
n_mels = 128


mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_fft=n_fft,
    hop_length=hop_length,
    n_mels=n_mels,
    power=2.0,
)


df = pd.read_csv(manifest_path)

print("Pairs:", len(df))
print("Mean:", mean)
print("Std:", std)

rows = []


for index, row in df.iterrows():

    clean_path = Path(
        row["clean_output_path"]
    )

    noisy_path = Path(
        row["noisy_output_path"]
    )

    clean, sr1 = torchaudio.load(
        str(clean_path)
    )

    noisy, sr2 = torchaudio.load(
        str(noisy_path)
    )

    if sr1 != sample_rate or sr2 != sample_rate:
        raise RuntimeError(
            f"Sample-rate mismatch for pair "
            f"{row['pair_id']}"
        )

    clean_mel = mel_transform(clean)
    noisy_mel = mel_transform(noisy)

    clean_logmel = torch.log(
        clean_mel + 1e-6
    )

    noisy_logmel = torch.log(
        noisy_mel + 1e-6
    )

    clean_norm = (
        clean_logmel - mean
    ) / std

    noisy_norm = (
        noisy_logmel - mean
    ) / std


    if clean_norm.shape != noisy_norm.shape:
        raise RuntimeError(
            f"Shape mismatch for pair "
            f"{row['pair_id']}"
        )


    split = row["split"]

    split_dir = (
        output_root / split
    )

    split_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        split_dir
        / f"pair_{int(row['pair_id']):06d}.pt"
    )


    torch.save(
        {
            "pair_id": int(row["pair_id"]),
            "split": split,
            "state": row["state"],
            "engine": row["engine"],
            "noise_class": row["noise_class"],
            "snr_db": float(
                row["snr_db_requested"]
            ),

            "clean": clean_norm.squeeze(0),
            "noisy": noisy_norm.squeeze(0),

            "clean_wav": str(clean_path),
            "noisy_wav": str(noisy_path),

            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "n_mels": n_mels,
            "normalization_mean": mean,
            "normalization_std": std,
        },
        output_path,
    )


    rows.append(
        {
            "pair_id": int(row["pair_id"]),
            "split": split,
            "state": row["state"],
            "noise_class": row["noise_class"],
            "snr_db": float(
                row["snr_db_requested"]
            ),
            "tensor_path": str(
                output_path.resolve()
            ),
            "mel_frequency_bins": (
                clean_norm.shape[-2]
            ),
            "mel_time_frames": (
                clean_norm.shape[-1]
            ),
        }
    )


    if (index + 1) % 100 == 0:
        print(
            f"Processed {index + 1}/{len(df)}"
        )


output_manifest = (
    output_root / "mel_pairs_manifest.csv"
)

pd.DataFrame(rows).to_csv(
    output_manifest,
    index=False,
)


print()
print("Finished.")
print("Saved tensors:", len(rows))
print("Manifest:", output_manifest)
print(
    "Example clean shape:",
    clean_norm.squeeze(0).shape,
)
print(
    "Example noisy shape:",
    noisy_norm.squeeze(0).shape,
)
