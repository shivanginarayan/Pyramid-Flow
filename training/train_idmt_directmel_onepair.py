from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from torch.optim import AdamW
from accelerate import Accelerator

from pyramid_dit import PyramidDiTForAudioGeneration


# ============================================================
# CONFIG
# ============================================================

repo_root = Path.home() / "Pyramid-Flow"

manifest_path = (
    repo_root
    / "finetune_data/idmt_datasec_mel_pairs"
    / "mel_pairs_manifest.csv"
)

checkpoint_dir = (
    repo_root
    / "audio_checkpoints_idmt_directmel_onepair"
)

checkpoint_dir.mkdir(
    parents=True,
    exist_ok=True,
)

NUM_STEPS = 100
LR = 1e-5

ORIGINAL_FREQ = 128
ORIGINAL_TIME = 259

PADDED_TIME = 288
PACK_FACTOR = 4

sample_ratios = [1, 1, 1]
stages = [1, 2, 4]


# ============================================================
# LOSSLESS DIRECT-MEL PACKING
# ============================================================

def pack_mel(mel):

    if tuple(mel.shape) != (
        ORIGINAL_FREQ,
        ORIGINAL_TIME,
    ):
        raise ValueError(
            f"Unexpected mel shape: {tuple(mel.shape)}"
        )

    # [128,259]
    x = mel.unsqueeze(0).unsqueeze(0)

    # [1,1,128,259]

    x = F.pad(
        x,
        (
            0,
            PADDED_TIME - ORIGINAL_TIME,
            0,
            0,
        ),
        value=0.0,
    )

    # [1,1,128,272]

    x = F.pixel_unshuffle(
        x,
        PACK_FACTOR,
    )

    # [1,16,32,68]

    x = x.unsqueeze(2)

    # [1,16,1,32,68]

    return x


def make_mask():

    mask = torch.ones(
        (
            1,
            1,
            ORIGINAL_FREQ,
            ORIGINAL_TIME,
        ),
        dtype=torch.float32,
    )

    mask = F.pad(
        mask,
        (
            0,
            PADDED_TIME - ORIGINAL_TIME,
            0,
            0,
        ),
        value=0.0,
    )

    mask = F.pixel_unshuffle(
        mask,
        PACK_FACTOR,
    )

    mask = mask.unsqueeze(2)

    return mask


# ============================================================
# LOAD ONE TRAINING PAIR
# ============================================================

df = pd.read_csv(
    manifest_path
)

train_df = df[
    df["split"] == "train"
].reset_index(drop=True)

row = train_df.iloc[0]

obj = torch.load(
    row["tensor_path"],
    map_location="cpu",
)

clean = obj["clean"].float()
noisy = obj["noisy"].float()

clean_packed = pack_mel(clean)
noisy_packed = pack_mel(noisy)

mask = make_mask()


print(
    "[INFO] Pair:",
    obj["pair_id"],
    obj["state"],
    obj["noise_class"],
    obj["snr_db"],
)

print(
    "[INFO] clean:",
    tuple(clean_packed.shape),
)

print(
    "[INFO] noisy:",
    tuple(noisy_packed.shape),
)


# ============================================================
# PF requires batch divisible by sum([1,1,1]) = 3.
#
# Repeat the SAME pair three times.
# This is only the one-pair overfit test.
# ============================================================

clean_packed = clean_packed.repeat(
    3, 1, 1, 1, 1
)

noisy_packed = noisy_packed.repeat(
    3, 1, 1, 1, 1
)

mask = mask.repeat(
    3, 1, 1, 1, 1
)

text = [
    "machinery audio",
    "machinery audio",
    "machinery audio",
]


# ============================================================
# MODEL
# ============================================================

accelerator = Accelerator(
    mixed_precision="bf16"
)

model = PyramidDiTForAudioGeneration(
    model_path=str(
        repo_root / "pyramid_flow_model"
    ),
    model_dtype="bf16",
    model_name="pyramid_flux",
    use_gradient_checkpointing=True,
    load_text_encoder=True,
    use_video_encoder=False,
    use_temporal_causal=True,
    sample_ratios=sample_ratios,
    stages=stages,
)

device = accelerator.device

model.dit.to(device)

if model.text_encoder is not None:
    model.text_encoder.to(device)


clean_packed = clean_packed.to(device)
noisy_packed = noisy_packed.to(device)
mask = mask.to(device)


model.dit.train()

optimizer = AdamW(
    model.dit.parameters(),
    lr=LR,
    weight_decay=1e-2,
)


# ============================================================
# TRAIN
# ============================================================

best_loss = float("inf")

print()
print(
    "[INFO] Starting direct-mel PF "
    "one-pair overfit"
)
print()


for step in range(NUM_STEPS):

    optimizer.zero_grad(
        set_to_none=True
    )

    # Keep diagnostic reproducible.
    torch.manual_seed(
        12345 + step
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            12345 + step
        )


    loss, log = model(
        packed_audio=clean_packed,
        noisy_packed_audio=noisy_packed,
        text=text,
        packed_audio_mask=mask,
        use_temporal_pyramid=False,
        accelerator=accelerator,
    )


    if not torch.isfinite(loss):

        print(
            f"[WARN] step={step + 1} "
            f"loss={loss.item()}"
        )

        continue


    accelerator.backward(loss)

    grad_norm = (
        torch.nn.utils.clip_grad_norm_(
            model.dit.parameters(),
            max_norm=1.0,
        )
    )

    optimizer.step()


    value = loss.detach().float().item()

    best_loss = min(
        best_loss,
        value,
    )


    print(
        f"step {step + 1:03d}/{NUM_STEPS} "
        f"loss={value:.6f} "
        f"best={best_loss:.6f} "
        f"grad={float(grad_norm):.4f}",
        flush=True,
    )


# ============================================================
# SAVE
# ============================================================

checkpoint = {
    "dit": model.dit.state_dict(),
    "optimizer": optimizer.state_dict(),
    "steps": NUM_STEPS,
    "best_loss": best_loss,
    "pair_id": int(
        obj["pair_id"]
    ),
    "representation": (
        "direct_normalized_logmel_"
        "pixel_unshuffle4"
    ),
    "pf_shape": (
        1,
        16,
        1,
        32,
        68,
    ),
}

save_path = (
    checkpoint_dir
    / "directmel_onepair_100steps.pt"
)

torch.save(
    checkpoint,
    save_path,
)

print()
print(
    "[INFO] Finished."
)

print(
    "[INFO] Best loss:",
    best_loss,
)

print(
    "[INFO] Saved:",
    save_path,
)
