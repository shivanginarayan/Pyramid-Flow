from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from pyramid_dit import PyramidDiTForAudioGeneration


ORIGINAL_FREQ = 128
ORIGINAL_TIME = 259
PADDED_TIME = 272
PACK_FACTOR = 4


def prepare_full_mel(mel):
    x = mel.unsqueeze(0).unsqueeze(0)

    x = F.pad(
        x,
        (0, PADDED_TIME - ORIGINAL_TIME, 0, 0),
        value=0.0,
    )

    return x


def build_mel_pyramid(mel):
    high = prepare_full_mel(mel)

    medium = F.interpolate(
        high,
        size=(64, 136),
        mode="bilinear",
        align_corners=False,
    )

    low = F.interpolate(
        high,
        size=(32, 68),
        mode="bilinear",
        align_corners=False,
    )

    return [low, medium, high]


def pack_stage(x):
    x = F.pixel_unshuffle(
        x,
        PACK_FACTOR,
    )

    return x.unsqueeze(2)


# ------------------------------------------------------------
# Load one existing pair
# ------------------------------------------------------------

root = Path(
    "finetune_data/idmt_datasec_mel_pairs"
)

df = pd.read_csv(
    root / "mel_pairs_manifest.csv"
)

obj = torch.load(
    df.iloc[0]["tensor_path"],
    map_location="cpu",
)

clean = obj["clean"].float()
noisy = obj["noisy"].float()

clean_pyramid = [
    pack_stage(x)
    for x in build_mel_pyramid(clean)
]

noisy_pyramid = [
    pack_stage(x)
    for x in build_mel_pyramid(noisy)
]


print("Input pyramid:")

for i in range(3):
    print(
        i,
        clean_pyramid[i].shape,
        noisy_pyramid[i].shape,
    )


# ------------------------------------------------------------
# We do NOT need to load the actual DiT for this test.
#
# Construct the wrapper object without calling __init__,
# then manually provide only the attributes needed by
# add_pyramid_denoising_path().
# ------------------------------------------------------------

model = object.__new__(
    PyramidDiTForAudioGeneration
)

model.stages = [1, 2, 4]
model.sample_ratios = [1, 1, 1]

from diffusion_schedulers import (
    PyramidFlowMatchEulerDiscreteScheduler
)

model.scheduler = (
    PyramidFlowMatchEulerDiscreteScheduler(
        shift=1.0,
        stages=3,
        stage_range=[
            0,
            1 / 3,
            2 / 3,
            1,
        ],
        gamma=1 / 3,
    )
)


# ------------------------------------------------------------
# Existing PF function expects total batch divisible by
# sum(sample_ratios)=3.
#
# Repeat our one pair 3 times ONLY for this path test.
# ------------------------------------------------------------

clean_pyramid = [
    x.repeat(3, 1, 1, 1, 1)
    for x in clean_pyramid
]

noisy_pyramid = [
    x.repeat(3, 1, 1, 1, 1)
    for x in noisy_pyramid
]


print()
print("Repeated for PF sample columns:")

for i in range(3):
    print(
        i,
        clean_pyramid[i].shape,
    )


# ------------------------------------------------------------
# Test our new helper
# ------------------------------------------------------------

(
    denoising_inputs,
    ratios,
    timesteps,
    targets,
) = model.get_audio_denoising_from_prebuilt_pyramid(
    clean_pyramid,
    noisy_pyramid,
)


print()
print("DENOISING INPUTS")

for stage_i, stage_items in enumerate(
    denoising_inputs
):
    print(
        f"Stage {stage_i}:"
    )

    for item_i, x in enumerate(
        stage_items
    ):
        print(
            f"  item {item_i}:",
            tuple(x.shape),
        )


print()
print("TARGETS")

for i, x in enumerate(targets):
    print(
        f"Stage {i}:",
        tuple(x.shape),
    )


print()
print("TIMESTEPS")

for i, x in enumerate(timesteps):
    print(
        f"Stage {i}:",
        tuple(x.shape),
        x,
    )


print()
print("RATIOS")

for i, x in enumerate(ratios):
    print(
        f"Stage {i}:",
        tuple(x.shape),
    )


print()
print(
    "PREBUILT TRUE-MEL "
    "DENOISING PATH TEST PASSED"
)
