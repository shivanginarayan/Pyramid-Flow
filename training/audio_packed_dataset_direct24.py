import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

def resolve_hpc_path(path_str: str, repo_root: Path) -> Path:
    path = Path(path_str)

    if path.exists():
        return path

    marker = "finetune_data/"
    if marker in path_str:
        relative_part = path_str.split(marker, 1)[1]
        repaired = repo_root / marker / relative_part
        if repaired.exists():
            return repaired

    return path


class PackedAudioTextDataset(Dataset):
    def __init__(self, jsonl_path: str, smoke_test_downsample: bool = False, smoke_test_size=(12, 20)):
        self.jsonl_path = Path(jsonl_path).expanduser()
        self.rows: List[Dict[str, Any]] = []
        self.smoke_test_downsample = smoke_test_downsample
        self.smoke_test_size = smoke_test_size

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

        if not self.rows:
            raise ValueError(f"No rows found in {jsonl_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]

        repo_root = Path(__file__).resolve().parent.parent

        packed_audio_path = resolve_hpc_path(row["packed_audio_latent"], repo_root)
        packed_audio_mask_path = resolve_hpc_path(row["packed_audio_mask"], repo_root)

        packed_audio_obj = torch.load(packed_audio_path, map_location="cpu")

        if isinstance(packed_audio_obj, dict):
            packed_audio = packed_audio_obj["packed_audio"]
            packed_audio_mask = packed_audio_obj["packed_audio_mask"]
        else:
            packed_audio = packed_audio_obj
            packed_audio_mask = torch.load(packed_audio_mask_path, map_location="cpu")

        text = row["text"]
        if not isinstance(text, str):
            text = str(text)

        if self.smoke_test_downsample:
            # SMOKE TEST ONLY:
            # Temporarily reduce the packed PF latent spatial size so the pipeline can run
            # end to end on limited compute. For real training, keep this disabled so the
            # original packed-audio resolution is preserved.
            packed_audio = torch.nn.functional.interpolate(
                packed_audio.squeeze(0), size=self.smoke_test_size, mode="bilinear"
            ).unsqueeze(0)

            packed_audio_mask = torch.nn.functional.interpolate(
                packed_audio_mask.squeeze(0), size=self.smoke_test_size, mode="nearest"
            ).unsqueeze(0)

        return {
            "packed_audio": packed_audio.float(),
            "packed_audio_mask": packed_audio_mask.float(),
            "text": text,
            "sample_id": row.get("sample_id", f"sample_{idx}"),
        }