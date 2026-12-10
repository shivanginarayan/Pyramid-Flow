"""Measure inference latency and peak CUDA memory for the three saved models.

Run each model in a separate process on the same GPU allocation. The timed
region starts with an already resident normalized log-Mel tensor and ends with
the denoised normalized log-Mel tensor on the GPU. It excludes model loading,
disk I/O, and CPU/GPU transfers.
"""

import argparse
import contextlib
import copy
import csv
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from experiment_common import MelPairs, RESULTS_DIR, pack, unpack


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def pf_components(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.dit.load_state_dict(checkpoint["dit"], strict=True)
    model.dit.to("cuda").eval()
    model.text_encoder.to("cuda").eval()
    with torch.no_grad():
        prompt, attention_mask, pooled = model.get_text_embeddings(
            ["machinery audio"], torch.zeros(1, dtype=torch.bool, device="cuda"),
            torch.device("cuda"),
        )
    return prompt, attention_mask, pooled


def pf_step(model, scheduler, current, prompt, attention_mask, pooled):
    scheduler._step_index = None
    for timestep in scheduler.timesteps:
        velocity = model.dit(
            sample=[[current]],
            timestep_ratio=timestep.reshape(1).to(dtype=model.dtype),
            encoder_hidden_states=prompt,
            encoder_attention_mask=attention_mask,
            pooled_projections=pooled,
        )[0]
        current = scheduler.step(velocity, timestep, current).prev_sample
    return current


def make_single():
    sys.path.insert(0, str(HERE / "single_scale_pf"))
    from train import make_model

    model = make_model(gradient_checkpointing=False)
    prompt, mask, pooled = pf_components(model, HERE / "single_scale_pf/checkpoints/best.pt")
    scheduler = copy.deepcopy(model.scheduler)
    scheduler.set_timesteps(24, stage_index=0, device="cuda")

    def infer(noisy):
        current = pack(noisy).to(dtype=model.dtype)
        current = pf_step(model, scheduler, current, prompt, mask, pooled)
        return unpack(current).float()

    return infer


def upsample_to(tensor, reference):
    b, c, t, h, w = tensor.shape
    x = F.interpolate(tensor.reshape(b * t, c, h, w), size=reference.shape[-2:], mode="nearest")
    return x.reshape(b, c, t, *reference.shape[-2:])


def make_three():
    from pyramid_dit import PyramidDiTForAudioGeneration

    model = PyramidDiTForAudioGeneration(
        model_path=str(ROOT / "pyramid_flow_model"), model_dtype="bf16",
        model_name="pyramid_flux", use_gradient_checkpointing=False,
        load_text_encoder=True, use_video_encoder=False, use_temporal_causal=True,
        sample_ratios=[1, 1, 1], stages=[1, 2, 4],
    )
    prompt, mask, pooled = pf_components(model, ROOT / "audio_checkpoints_idmt_directmel_full/best.pt")
    schedulers = []
    for stage in range(3):
        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(8, stage_index=stage, device="cuda")
        schedulers.append(scheduler)
    starts, ends = model.scheduler.start_sigmas, model.scheduler.end_sigmas

    def infer(noisy):
        pyramid = model.get_pyramid_latent(pack(noisy).to(dtype=model.dtype), 2)
        first = pf_step(model, schedulers[0], pyramid[0], prompt, mask, pooled)
        clean_low = (first - float(ends[0]) * pyramid[0]) / (1 - float(ends[0]))
        second_start = float(starts[1]) * pyramid[1] + (1 - float(starts[1])) * upsample_to(clean_low, pyramid[1])
        second = pf_step(model, schedulers[1], second_start, prompt, mask, pooled)
        clean_medium = (second - float(ends[1]) * pyramid[1]) / (1 - float(ends[1]))
        third_start = float(starts[2]) * pyramid[2] + (1 - float(starts[2])) * upsample_to(clean_medium, pyramid[2])
        third = pf_step(model, schedulers[2], third_start, prompt, mask, pooled)
        return unpack(third).float()

    return infer


def make_flowse():
    sys.path.insert(0, str(HERE / "flowse"))
    from flowse_idmt import build_model, no_transcript

    checkpoint = torch.load(HERE / "flowse/checkpoints/best.pt", map_location="cpu", weights_only=True)
    arch = checkpoint["architecture"]
    model = build_model(arch["dim"], arch["depth"], arch["heads"], checkpoint_activations=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to("cuda").eval()
    text = no_transcript(1, torch.device("cuda"))

    def infer(noisy):
        denoised, _ = model.sample(
            cond=noisy.transpose(1, 2).contiguous(), text=text, steps=24,
            cfg_strength=0.0, drop_text=False,
        )
        return denoised.transpose(1, 2).float()

    return infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("three_stage_pf", "single_scale_pf", "flowse"))
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a CUDA GPU")
    if args.samples < 1 or args.warmups < 1:
        raise ValueError("samples and warmups must be positive")

    # All model processes see the same ordered, existing test pairs.
    dataset = MelPairs("test")
    count = min(args.samples + args.warmups, len(dataset))
    indices = [round(i * (len(dataset) - 1) / (count - 1)) for i in range(count)]
    samples = [dataset[i] for i in indices]
    noisy = [item["noisy"].unsqueeze(0).to("cuda") for item in samples]
    infer = {"three_stage_pf": make_three, "single_scale_pf": make_single,
             "flowse": make_flowse}[args.model]()
    torch.cuda.synchronize()
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), torch.inference_mode():
        for sample in noisy[:args.warmups]:
            result = infer(sample)
            if tuple(result.shape) != (1, 128, 259):
                raise ValueError(f"Unexpected output shape: {tuple(result.shape)}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for sample in noisy[args.warmups:]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            infer(sample)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

    result = {
        "model": args.model,
        "device": torch.cuda.get_device_name(),
        "test_pairs": len(times),
        "warmup_pairs": args.warmups,
        "model_evaluations_per_pair": 24,
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "measurement": "CUDA events; resident inputs to GPU output; excludes loading and file I/O",
    }
    output = RESULTS_DIR / "resource_benchmark" / f"{args.model}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
