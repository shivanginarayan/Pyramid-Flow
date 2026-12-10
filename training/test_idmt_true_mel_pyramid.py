from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F


# ============================================================
# Configuration
# ============================================================

ORIGINAL_FREQ = 128
ORIGINAL_TIME = 259

PADDED_FREQ = 128
PADDED_TIME = 272

PACK_FACTOR = 4


# ============================================================
# Load one existing clean/noisy mel pair
# ============================================================

root = Path(
    "finetune_data/idmt_datasec_mel_pairs"
)

manifest = pd.read_csv(
    root / "mel_pairs_manifest.csv"
)

row = manifest.iloc[0]

obj = torch.load(
    row["tensor_path"],
    map_location="cpu",
)

clean = obj["clean"].float()
noisy = obj["noisy"].float()

print("Original clean:", clean.shape)
print("Original noisy:", noisy.shape)


# ============================================================
# Pad mel in actual mel space
# ============================================================

def prepare_full_mel(mel):

    if mel.shape != (
        ORIGINAL_FREQ,
        ORIGINAL_TIME,
    ):
        raise ValueError(
            f"Unexpected mel shape: "
            f"{tuple(mel.shape)}"
        )

    x = mel.unsqueeze(0).unsqueeze(0)

    # [1,1,128,259]

    x = F.pad(
        x,
        (
            0,
            PADDED_TIME - ORIGINAL_TIME,
            0,
            PADDED_FREQ - ORIGINAL_FREQ,
        ),
        value=0.0,
    )

    # [1,1,128,272]

    return x


# ============================================================
# Build TRUE mel-space pyramid
#
# Important:
# downsample BEFORE packing.
# ============================================================

def build_mel_pyramid(mel):

    high = prepare_full_mel(mel)

    # full / fine
    # [1,1,128,272]

    medium = F.interpolate(
        high,
        size=(64, 136),
        mode="bilinear",
        align_corners=False,
    )

    # [1,1,64,136]

    low = F.interpolate(
        high,
        size=(32, 68),
        mode="bilinear",
        align_corners=False,
    )

    # [1,1,32,68]

    return [
        low,
        medium,
        high,
    ]


# ============================================================
# Pack each mel stage separately
#
# 4x4 local mel blocks become 16 channels.
# ============================================================

def pack_stage(mel_stage):

    h = mel_stage.shape[-2]
    w = mel_stage.shape[-1]

    if (
        h % PACK_FACTOR != 0
        or w % PACK_FACTOR != 0
    ):
        raise ValueError(
            f"Stage shape cannot be packed: "
            f"{tuple(mel_stage.shape)}"
        )

    packed = F.pixel_unshuffle(
        mel_stage,
        PACK_FACTOR,
    )

    # [B,16,H/4,W/4]

    packed = packed.unsqueeze(2)

    # [B,16,T=1,H/4,W/4]

    return packed


# ============================================================
# Mask pyramid
#
# Build mask in mel space first.
# Resize with nearest-neighbor.
# Then pack exactly like the data.
# ============================================================

def build_mask_pyramid():

    high = torch.ones(
        (
            1,
            1,
            ORIGINAL_FREQ,
            ORIGINAL_TIME,
        ),
        dtype=torch.float32,
    )

    high = F.pad(
        high,
        (
            0,
            PADDED_TIME - ORIGINAL_TIME,
            0,
            0,
        ),
        value=0.0,
    )

    medium = F.interpolate(
        high,
        size=(64, 136),
        mode="nearest",
    )

    low = F.interpolate(
        high,
        size=(32, 68),
        mode="nearest",
    )

    return [
        pack_stage(low),
        pack_stage(medium),
        pack_stage(high),
    ]


# ============================================================
# Construct clean/noisy true pyramids
# ============================================================

clean_mel_pyramid = (
    build_mel_pyramid(clean)
)

noisy_mel_pyramid = (
    build_mel_pyramid(noisy)
)

clean_pf_pyramid = [
    pack_stage(x)
    for x in clean_mel_pyramid
]

noisy_pf_pyramid = [
    pack_stage(x)
    for x in noisy_mel_pyramid
]

mask_pyramid = (
    build_mask_pyramid()
)


# ============================================================
# Print mel-space stages
# ============================================================

print()
print("MEL-SPACE PYRAMID")

for i, x in enumerate(
    clean_mel_pyramid
):
    print(
        f"Stage {i}:",
        tuple(x.shape),
    )


# ============================================================
# Print PF-packed stages
# ============================================================

print()
print("PF-PACKED PYRAMID")

for i, x in enumerate(
    clean_pf_pyramid
):
    print(
        f"Stage {i}:",
        tuple(x.shape),
    )


print()
print("MASK PYRAMID")

for i, x in enumerate(
    mask_pyramid
):
    print(
        f"Stage {i}:",
        tuple(x.shape),
        "values=",
        torch.unique(x).tolist(),
    )


# ============================================================
# Verify FULL/FINE stage is exactly reversible
# ============================================================

high_pf = clean_pf_pyramid[-1]

recovered = F.pixel_shuffle(
    high_pf.squeeze(2),
    PACK_FACTOR,
)

# [1,1,128,272]

recovered = recovered[
    :,
    :,
    :ORIGINAL_FREQ,
    :ORIGINAL_TIME,
]

recovered = (
    recovered
    .squeeze(0)
    .squeeze(0)
)

error = (
    recovered - clean
).abs().max().item()

print()
print(
    "Fine-stage roundtrip max error:",
    error,
)

if error != 0.0:
    raise RuntimeError(
        "Fine-stage packing is not "
        "exactly reversible."
    )


# ============================================================
# Verify coarse-to-fine doubling
# ============================================================

expected_shapes = [
    (1, 16, 1, 8, 17),
    (1, 16, 1, 16, 34),
    (1, 16, 1, 32, 68),
]

for actual, expected in zip(
    clean_pf_pyramid,
    expected_shapes,
):
    if tuple(actual.shape) != expected:
        raise RuntimeError(
            f"Expected {expected}, "
            f"got {tuple(actual.shape)}"
        )


# ============================================================
# Metadata
# ============================================================

print()
print("Pair ID:", obj["pair_id"])
print("State:", obj["state"])
print(
    "Noise class:",
    obj["noise_class"],
)
print("SNR:", obj["snr_db"])

print()
print(
    "TRUE MEL-SPACE "
    "COARSE→MEDIUM→FINE "
    "PYRAMID TEST PASSED"
)
