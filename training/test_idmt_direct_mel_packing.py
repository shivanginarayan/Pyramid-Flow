from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F


# ============================================================
# Load one prepared mel pair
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
# Direct mel -> PF packing
#
# Input:
#   [128,259]
#
# Pad time to 272.
#
# pixel_unshuffle(4):
#   [B,1,128,272]
#       ->
#   [B,16,32,68]
#
# Add PF temporal dimension:
#   [B,16,1,32,68]
# ============================================================

ORIGINAL_FREQ = 128
ORIGINAL_TIME = 259

PADDED_TIME = 272
PACK_FACTOR = 4


def pack_mel_to_pf(mel):
    if mel.shape != (
        ORIGINAL_FREQ,
        ORIGINAL_TIME,
    ):
        raise ValueError(
            f"Expected "
            f"[{ORIGINAL_FREQ},{ORIGINAL_TIME}], "
            f"got {tuple(mel.shape)}"
        )

    # [128,259]
    mel = mel.unsqueeze(0).unsqueeze(0)

    # [1,1,128,259]

    pad_right = (
        PADDED_TIME
        - ORIGINAL_TIME
    )

    mel_padded = F.pad(
        mel,
        (
            0,
            pad_right,
            0,
            0,
        ),
        value=0.0,
    )

    # [1,1,128,272]

    packed = F.pixel_unshuffle(
        mel_padded,
        PACK_FACTOR,
    )

    # [1,16,32,68]

    packed = packed.unsqueeze(2)

    # [1,16,1,32,68]

    # --------------------------------------------
    # Build exact validity mask.
    # --------------------------------------------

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
            pad_right,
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

    return packed, mask


def unpack_pf_to_mel(packed):
    if packed.shape != (
        1,
        16,
        1,
        32,
        68,
    ):
        raise ValueError(
            "Unexpected packed shape: "
            f"{tuple(packed.shape)}"
        )

    x = packed.squeeze(2)

    # [1,16,32,68]

    x = F.pixel_shuffle(
        x,
        PACK_FACTOR,
    )

    # [1,1,128,272]

    x = x[
        :,
        :,
        :ORIGINAL_FREQ,
        :ORIGINAL_TIME,
    ]

    # [1,1,128,259]

    return x.squeeze(0).squeeze(0)


# ============================================================
# Pack clean and noisy
# ============================================================

clean_pf, clean_mask = (
    pack_mel_to_pf(clean)
)

noisy_pf, noisy_mask = (
    pack_mel_to_pf(noisy)
)

print()
print("Packed clean:", clean_pf.shape)
print("Packed noisy:", noisy_pf.shape)
print("Mask:", clean_mask.shape)

print(
    "Mask values:",
    torch.unique(clean_mask).tolist(),
)

print(
    "Valid mask elements:",
    int(clean_mask.sum().item()),
)

print(
    "Total packed elements:",
    clean_mask.numel(),
)


# ============================================================
# Exact roundtrip test
# ============================================================

clean_recovered = (
    unpack_pf_to_mel(clean_pf)
)

noisy_recovered = (
    unpack_pf_to_mel(noisy_pf)
)

clean_error = (
    clean_recovered - clean
).abs().max().item()

noisy_error = (
    noisy_recovered - noisy
).abs().max().item()

print()
print(
    "Clean roundtrip max error:",
    clean_error,
)

print(
    "Noisy roundtrip max error:",
    noisy_error,
)

if clean_error != 0.0:
    raise RuntimeError(
        "Clean packing is not exactly reversible."
    )

if noisy_error != 0.0:
    raise RuntimeError(
        "Noisy packing is not exactly reversible."
    )


# ============================================================
# Simulate the existing PF spatial pyramid
# ============================================================

def make_pyramid(x):
    result = [x]

    temp = x.shape[-3]
    height = x.shape[-2]
    width = x.shape[-1]

    for _ in range(2):
        height //= 2
        width //= 2

        current = result[-1]

        current = current.permute(
            0, 2, 1, 3, 4
        )

        b, t, c, h, w = (
            current.shape
        )

        current = current.reshape(
            b * t,
            c,
            h,
            w,
        )

        current = F.interpolate(
            current,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        current = current.reshape(
            b,
            t,
            c,
            height,
            width,
        )

        current = current.permute(
            0, 2, 1, 3, 4
        )

        result.append(current)

    return list(reversed(result))


pyramid = make_pyramid(clean_pf)

print()
print("PF pyramid shapes:")

for i, stage in enumerate(pyramid):
    print(
        f"Stage {i}:",
        tuple(stage.shape),
    )


# ============================================================
# Metadata
# ============================================================

print()
print("Pair ID:", obj["pair_id"])
print("State:", obj["state"])
print("Noise class:", obj["noise_class"])
print("SNR:", obj["snr_db"])

print()
print("DIRECT MEL PACKING TEST PASSED")
