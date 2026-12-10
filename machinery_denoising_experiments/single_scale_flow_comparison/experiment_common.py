"""Read the existing IDMT/DataSEC split and its normalized log-Mel pairs."""

from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
REPO_ROOT = EXPERIMENT_DIR.parents[1]
MANIFEST = REPO_ROOT / "finetune_data/idmt_datasec_mel_pairs/mel_pairs_manifest.csv"
FREQ_BINS = 128
TIME_FRAMES = 259
PADDED_TIME = 288
PACK_FACTOR = 4


def split_rows(split):
    rows = pd.read_csv(MANIFEST)
    selected = rows.loc[rows["split"] == split].reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"No {split} rows found in {MANIFEST}")
    return selected


class MelPairs(Dataset):
    def __init__(self, split):
        self.rows = split_rows(split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        pair = torch.load(row["tensor_path"], map_location="cpu")
        clean = pair["clean"].float()
        noisy = pair["noisy"].float()
        if clean.shape != (FREQ_BINS, TIME_FRAMES) or noisy.shape != clean.shape:
            raise ValueError(f"Unexpected Mel shape for pair {row['pair_id']}")
        return {
            "pair_id": int(row["pair_id"]),
            "clean": clean,
            "noisy": noisy,
            "state": row["state"],
            "noise_class": row["noise_class"],
            "snr_db": float(row["snr_db"]),
        }


def pack(mel):
    """[B,128,259] -> [B,16,1,32,72], as in the three-stage PF run."""
    if mel.ndim != 3 or mel.shape[1:] != (FREQ_BINS, TIME_FRAMES):
        raise ValueError(f"Unexpected batch shape: {tuple(mel.shape)}")
    return F.pixel_unshuffle(F.pad(mel[:, None], (0, PADDED_TIME - TIME_FRAMES)), PACK_FACTOR)[:, :, None]


def unpack(packed):
    return F.pixel_shuffle(packed.squeeze(2), PACK_FACTOR)[:, 0, :, :TIME_FRAMES]


def pack_mask(batch_size, device):
    mask = torch.ones((batch_size, FREQ_BINS, TIME_FRAMES), device=device)
    return pack(mask)


def save_test_results(model_name, rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "per_sample.csv", index=False)
    summary = pd.DataFrame([{
        "method": model_name,
        "n": len(frame),
        "noisy_mse": frame["noisy_mse"].mean(),
        "denoised_mse": frame["denoised_mse"].mean(),
        "error_reduction_pct": 100 * (1 - frame["denoised_mse"].mean() / frame["noisy_mse"].mean()),
        "samples_improved": int((frame["denoised_mse"] < frame["noisy_mse"]).sum()),
    }])
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
