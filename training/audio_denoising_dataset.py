import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class BarkDenoisingDataset(Dataset):
    """
    Dataset for paired acoustic denoising.

    Each row has:
    - noisy_packed_audio_latent: input / start point
    - clean_packed_audio_latent: target / end point
    """

    def __init__(
        self,
        jsonl_path,
        smoke_test_downsample=False,
        smoke_test_size=(32, 48),
    ):
        self.jsonl_path = Path(jsonl_path)
        self.smoke_test_downsample = smoke_test_downsample
        self.smoke_test_size = smoke_test_size

        self.rows = []
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

        print(f"[INFO] Loaded denoising rows: {len(self.rows)}")

    def __len__(self):
        return len(self.rows)

    def _load_packed_tensor_and_mask(self, path):
        obj = torch.load(path, map_location="cpu")

        if isinstance(obj, dict):
            packed_audio = obj["packed_audio"]
            packed_audio_mask = obj.get("packed_audio_mask", torch.ones_like(packed_audio))
        else:
            packed_audio = obj
            packed_audio_mask = torch.ones_like(packed_audio)

        packed_audio = packed_audio.float()
        packed_audio_mask = packed_audio_mask.float()

        if self.smoke_test_downsample:
            # Input is [B, C, T, H, W].
            # Downsample only H/W for quick memory tests.
            b, c, t, h, w = packed_audio.shape
            new_h, new_w = self.smoke_test_size

            packed_audio_2d = packed_audio.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            packed_audio_2d = F.interpolate(
                packed_audio_2d,
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            )
            packed_audio = packed_audio_2d.reshape(b, t, c, new_h, new_w).permute(0, 2, 1, 3, 4)

            mask_2d = packed_audio_mask.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            mask_2d = F.interpolate(
                mask_2d,
                size=(new_h, new_w),
                mode="nearest",
            )
            packed_audio_mask = mask_2d.reshape(b, t, c, new_h, new_w).permute(0, 2, 1, 3, 4)

        return packed_audio, packed_audio_mask

    def __getitem__(self, idx):
        row = self.rows[idx]

        clean_path = row["clean_packed_audio_latent"]
        noisy_path = row["noisy_packed_audio_latent"]

        clean_packed_audio, clean_mask = self._load_packed_tensor_and_mask(clean_path)
        noisy_packed_audio, noisy_mask = self._load_packed_tensor_and_mask(noisy_path)

        # Use clean mask as the training mask.
        # Clean/noisy shapes should match exactly.
        if clean_packed_audio.shape != noisy_packed_audio.shape:
            raise ValueError(
                f"Shape mismatch for {row['sample_id']}: "
                f"clean={tuple(clean_packed_audio.shape)}, "
                f"noisy={tuple(noisy_packed_audio.shape)}"
            )

        return {
            "sample_id": row["sample_id"],
            "text": row.get("text", "Denoise the dog bark audio and recover the clean sound."),
            "clean_packed_audio": clean_packed_audio,
            "noisy_packed_audio": noisy_packed_audio,
            "packed_audio_mask": clean_mask,
        }
