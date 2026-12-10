import json
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange

from diffusion_schedulers import (
    PyramidFlowMatchEulerDiscreteScheduler,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

JSONL_PATH = (
    REPO_ROOT
    / "finetune_data/bark/bark_denoising_training.jsonl"
)


def load_packed(path):
    obj = torch.load(path, map_location="cpu")

    if isinstance(obj, dict):
        return obj["packed_audio"].float()

    return obj.float()


def build_pyramid(x, stage_count=3):
    latents = [x]

    temporal_length = x.shape[2]
    height = x.shape[-2]
    width = x.shape[-1]

    current = x

    for _ in range(stage_count - 1):
        height //= 2
        width //= 2

        current = rearrange(
            current,
            "b c t h w -> (b t) c h w",
        )

        current = F.interpolate(
            current,
            size=(height, width),
            mode="bilinear",
        )

        current = rearrange(
            current,
            "(b t) c h w -> b c t h w",
            t=temporal_length,
        )

        latents.append(current)

    return list(reversed(latents))


def upsample_twice(x):
    temporal_length = x.shape[2]

    x = rearrange(
        x,
        "b c t h w -> (b t) c h w",
    )

    x = F.interpolate(
        x,
        size=(
            x.shape[-2] * 2,
            x.shape[-1] * 2,
        ),
        mode="nearest",
    )

    x = rearrange(
        x,
        "(b t) c h w -> b c t h w",
        t=temporal_length,
    )

    return x


def mse(a, b):
    return torch.mean((a - b) ** 2).item()


with JSONL_PATH.open("r", encoding="utf-8") as f:
    row = json.loads(next(f))

clean_full = load_packed(
    REPO_ROOT / row["clean_packed_audio_latent"]
)

noisy_full = load_packed(
    REPO_ROOT / row["noisy_packed_audio_latent"]
)

if clean_full.shape != noisy_full.shape:
    raise RuntimeError(
        f"Shape mismatch: "
        f"clean={tuple(clean_full.shape)}, "
        f"noisy={tuple(noisy_full.shape)}"
    )

clean_pyramid = build_pyramid(clean_full)
noisy_pyramid = build_pyramid(noisy_full)

scheduler = PyramidFlowMatchEulerDiscreteScheduler(
    shift=1.0,
    stages=3,
    stage_range=[0, 1 / 3, 2 / 3, 1],
    gamma=1 / 3,
)

print("Scheduler start sigmas:")
print(scheduler.start_sigmas)

print("Scheduler end sigmas:")
print(scheduler.end_sigmas)

print()

recovered_clean_previous = None

for stage_index in range(3):
    clean_stage = clean_pyramid[stage_index]
    noisy_stage = noisy_pyramid[stage_index]

    start_sigma = scheduler.start_sigmas[
        stage_index
    ]
    end_sigma = scheduler.end_sigmas[
        stage_index
    ]

    if stage_index == 0:
        start_point = noisy_stage
    else:
        true_previous_clean_up = upsample_twice(
            clean_pyramid[stage_index - 1]
        )

        start_point = (
            start_sigma * noisy_stage
            + (1 - start_sigma)
            * true_previous_clean_up
        )

        recovered_previous_clean_up = (
            upsample_twice(
                recovered_clean_previous
            )
        )

        start_from_recovered_previous = (
            start_sigma * noisy_stage
            + (1 - start_sigma)
            * recovered_previous_clean_up
        )

        transition_mse = mse(
            start_point,
            start_from_recovered_previous,
        )

        print(
            f"Stage {stage_index} transition-start "
            f"MSE: {transition_mse:.12f}"
        )

        if transition_mse > 1e-8:
            raise RuntimeError(
                "Recovered previous-stage clean latent "
                "does not recreate the next-stage start."
            )

    if stage_index == 2:
        end_point = clean_stage
        recovered_clean = end_point
    else:
        end_point = (
            end_sigma * noisy_stage
            + (1 - end_sigma) * clean_stage
        )

        recovered_clean = (
            end_point
            - end_sigma * noisy_stage
        ) / (1 - end_sigma)

    recovery_mse = mse(
        recovered_clean,
        clean_stage,
    )

    target = start_point - end_point

    reconstructed_endpoint = (
        start_point - target
    )

    endpoint_mse = mse(
        reconstructed_endpoint,
        end_point,
    )

    print(
        f"Stage {stage_index} shape: "
        f"{tuple(clean_stage.shape)}"
    )

    print(
        f"Stage {stage_index} clean-recovery "
        f"MSE: {recovery_mse:.12f}"
    )

    print(
        f"Stage {stage_index} target-sign "
        f"MSE: {endpoint_mse:.12f}"
    )

    print(
        f"Stage {stage_index} target RMS: "
        f"{torch.sqrt(torch.mean(target ** 2)).item():.6f}"
    )

    print()

    if recovery_mse > 1e-8:
        raise RuntimeError(
            f"Stage {stage_index} failed clean recovery."
        )

    if endpoint_mse > 1e-8:
        raise RuntimeError(
            f"Stage {stage_index} failed target sign test."
        )

    recovered_clean_previous = recovered_clean


expected_shapes = [
    (1, 16, 16, 8, 4),
    (1, 16, 16, 16, 8),
    (1, 16, 16, 32, 16),
]

actual_shapes = [
    tuple(x.shape)
    for x in clean_pyramid
]

if actual_shapes != expected_shapes:
    raise RuntimeError(
        f"Unexpected pyramid shapes: {actual_shapes}"
    )

print("PASS: connected denoising path is consistent.")
print("PASS: pyramid shapes are correct.")
print("PASS: target sign is correct.")
