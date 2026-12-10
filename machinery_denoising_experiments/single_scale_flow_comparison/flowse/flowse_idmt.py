"""Use the official FlowSE DiT/CFM on the existing 44.1 kHz IDMT Mel pairs.

The published speech checkpoint expects 24 kHz / 100 Mel bins, so this
128-bin architecture is initialized from scratch. No official files are edited.
"""

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor_deps"))
sys.path.insert(0, str(HERE / "official"))
sys.path.insert(0, str(HERE.parent))

from experiment_common import MelPairs, save_test_results  # noqa: E402


def build_model(dim=1024, depth=22, heads=16, checkpoint_activations=True):
    from model import CFM, DiT

    transformer = DiT(
        dim=dim,
        depth=depth,
        heads=heads,
        dim_head=dim // heads,
        ff_mult=2,
        mel_dim=128,
        text_num_embeds=1,
        text_dim=512,
        conv_layers=4,
        checkpoint_activations=checkpoint_activations,
    )
    return CFM(
        transformer=transformer,
        sigma=0.0,
        audio_drop_prob=0.0,
        cond_drop_prob=0.0,
        num_channels=128,
        mel_spec_kwargs={
            "n_fft": 2048,
            "hop_length": 512,
            "win_length": 2048,
            "n_mel_channels": 128,
            "target_sample_rate": 44100,
            "mel_spec_type": "vocos",
        },
    )


def as_flowse_input(batch, device):
    """[B, F, T] -> [B, T, F] in the same normalized log-Mel units."""
    return batch.to(device).transpose(1, 2).contiguous()


def no_transcript(batch_size, device):
    """The official text embedding maps -1 to its null character token."""
    import torch
    return torch.full((batch_size, 1), -1, device=device, dtype=torch.long)
