import copy
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange


repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from pyramid_dit import PyramidDiTForAudioGeneration


NUM_INFERENCE_STEPS = int(
    os.environ.get("BARK_DENOISE_STEPS", "8")
)

MAX_SAMPLES = int(
    os.environ.get("BARK_MAX_SAMPLES", "1")
)

MODEL_DTYPE = "bf16"
SAMPLE_RATIOS = [1, 1, 1]
STAGES = [1, 2, 4]

JSONL_PATH = (
    repo_root
    / "finetune_data/bark/debug/"
    "bark_denoising_connected_noise100_one_sample.jsonl"
)

CHECKPOINT_PATH = (
    repo_root
    / "audio_checkpoints_bark_denoising_"
    "connected_noise100_one_sample/latest.pt"
)

OUTPUT_DIR = (
    repo_root
    / "finetune_data/bark/"
    f"predicted_clean_bark_latents_connected_noise100_"
    f"{NUM_INFERENCE_STEPS}steps"
)


def resolve_path(value):
    path = Path(value)

    if not path.is_absolute():
        path = repo_root / path

    return path


def load_packed_tensor(path_value):
    path = resolve_path(path_value)

    obj = torch.load(path, map_location="cpu")

    if torch.is_tensor(obj):
        packed = obj
        mask = torch.ones_like(packed)
        metadata = {}
    elif isinstance(obj, dict):
        packed = None

        for key in (
            "packed_audio",
            "pred_packed_audio",
            "latent",
            "tensor",
        ):
            if key in obj:
                packed = obj[key]
                break

        if packed is None:
            raise KeyError(
                f"Could not find packed tensor in {path}. "
                f"Available keys: {list(obj.keys())}"
            )

        mask = obj.get(
            "packed_audio_mask",
            torch.ones_like(packed),
        )

        metadata = {
            key: value
            for key, value in obj.items()
            if key not in {
                "packed_audio",
                "pred_packed_audio",
                "packed_audio_mask",
            }
        }
    else:
        raise TypeError(
            f"Unsupported packed object type: {type(obj)}"
        )

    if packed.ndim == 4:
        packed = packed.unsqueeze(0)

    if mask.ndim == 4:
        mask = mask.unsqueeze(0)

    return (
        packed.float(),
        mask.float(),
        metadata,
    )


def upsample_to(x, reference):
    """
    Spatially upsample [B,C,T,H,W] to match reference H,W.
    Temporal length and channel count are unchanged.
    """

    temporal_length = x.shape[2]

    x_2d = rearrange(
        x,
        "b c t h w -> (b t) c h w",
    )

    x_2d = F.interpolate(
        x_2d,
        size=reference.shape[-2:],
        mode="nearest",
    )

    return rearrange(
        x_2d,
        "(b t) c h w -> b c t h w",
        t=temporal_length,
    )


def mse(a, b):
    return torch.mean((a.float() - b.float()) ** 2).item()


def masked_mse(a, b, mask):
    error = (a.float() - b.float()) ** 2

    mask = mask.float()

    if mask.shape != error.shape:
        mask = mask.expand_as(error)

    return (
        (error * mask).sum()
        / mask.sum().clamp(min=1.0)
    ).item()


def rms(x):
    return torch.sqrt(
        torch.mean(x.float() ** 2)
    ).item()


def load_rows():
    rows = []

    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    # The diagnostic JSONL contains the same row three times
    # to make one complete training batch. Predict each
    # sample only once.
    unique_rows = []
    seen_ids = set()

    for row in rows:
        sample_id = row["sample_id"]

        if sample_id in seen_ids:
            continue

        seen_ids.add(sample_id)
        unique_rows.append(row)

    if MAX_SAMPLES > 0:
        unique_rows = unique_rows[:MAX_SAMPLES]

    return unique_rows


def main():
    if NUM_INFERENCE_STEPS < 1:
        raise ValueError(
            "BARK_DENOISE_STEPS must be at least 1."
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_rows()

    print(f"[INFO] Unique prediction rows: {len(rows)}")
    print(
        f"[INFO] Connected inference steps per stage: "
        f"{NUM_INFERENCE_STEPS}"
    )
    print(f"[INFO] Checkpoint: {CHECKPOINT_PATH}")
    print(f"[INFO] Output directory: {OUTPUT_DIR}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[INFO] Device: {device}")

    model = PyramidDiTForAudioGeneration(
        model_path=str(repo_root / "pyramid_flow_model"),
        model_dtype=MODEL_DTYPE,
        model_name="pyramid_flux",
        use_gradient_checkpointing=False,
        load_text_encoder=True,
        use_video_encoder=False,
        use_temporal_causal=True,
        sample_ratios=SAMPLE_RATIOS,
        stages=STAGES,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
    )

    model.dit.load_state_dict(checkpoint["dit"])

    print(
        f"[INFO] Loaded checkpoint step: "
        f"{checkpoint.get('global_step')}"
    )

    model.dit.to(device)
    model.dit.eval()

    if model.text_encoder is not None:
        model.text_encoder.to(device)
        model.text_encoder.eval()

    # One independent local Euler scheduler per stage.
    stage_schedulers = []

    for stage_index in range(len(STAGES)):
        scheduler = copy.deepcopy(model.scheduler)

        scheduler.set_timesteps(
            num_inference_steps=NUM_INFERENCE_STEPS,
            stage_index=stage_index,
            device=device,
        )

        stage_schedulers.append(scheduler)

    start_sigmas = model.scheduler.start_sigmas
    end_sigmas = model.scheduler.end_sigmas

    print(f"[INFO] Global start sigmas: {start_sigmas}")
    print(f"[INFO] Global end sigmas: {end_sigmas}")

    for row in rows:
        sample_id = row["sample_id"]

        noisy_full, noisy_mask, noisy_metadata = (
            load_packed_tensor(
                row["noisy_packed_audio_latent"]
            )
        )

        clean_full, clean_mask, _ = load_packed_tensor(
            row["clean_packed_audio_latent"]
        )

        noisy_full = noisy_full.to(
            device=device,
            dtype=model.dtype,
        )

        clean_full_device = clean_full.to(
            device=device,
            dtype=model.dtype,
        )

        # Pyramid order:
        # 0 = low, 1 = medium, 2 = high.
        noisy_pyramid = model.get_pyramid_latent(
            noisy_full,
            len(model.stages) - 1,
        )

        clean_pyramid = model.get_pyramid_latent(
            clean_full_device,
            len(model.stages) - 1,
        )

        prompt = row.get(
            "text",
            "Denoise the dog bark audio and recover "
            "the clean sound.",
        )

        # Keep the known working three-group DiT interface.
        text_batch = [prompt] * len(STAGES)

        rand_idx = torch.zeros(
            len(STAGES),
            device=device,
            dtype=torch.bool,
        )

        (
            prompt_embeds,
            prompt_attention_mask,
            pooled_prompt_embeds,
        ) = model.get_text_embeddings(
            text_batch,
            rand_idx,
            device,
        )

        # These placeholders preserve the three-stage grouped
        # input format used during training. Only the active
        # stage output is used at each point.
        stage_placeholders = [
            latent.clone()
            for latent in noisy_pyramid
        ]

        print()
        print(f"[INFO] Predicting: {sample_id}")

        for stage_index, latent in enumerate(noisy_pyramid):
            print(
                f"[DEBUG] noisy stage {stage_index}: "
                f"shape={tuple(latent.shape)}, "
                f"mean={latent.float().mean().item():.6f}, "
                f"std={latent.float().std().item():.6f}"
            )

        def integrate_stage(stage_index, start_latent):
            scheduler = stage_schedulers[stage_index]

            # Reset in case more than one sample is predicted.
            scheduler._step_index = None

            current = start_latent.clone()

            for step_index in range(NUM_INFERENCE_STEPS):
                sample_list = []

                for group_index in range(len(STAGES)):
                    if group_index == stage_index:
                        sample_list.append([current])
                    else:
                        sample_list.append(
                            [stage_placeholders[group_index]]
                        )

                timestep_values = []

                for group_index, group_scheduler in enumerate(
                    stage_schedulers
                ):
                    if group_index == stage_index:
                        timestep = group_scheduler.timesteps[
                            step_index
                        ]
                    else:
                        # Valid placeholder timestep. Its output
                        # is ignored.
                        timestep = group_scheduler.timesteps[0]

                    timestep_values.append(
                        timestep.reshape(1)
                    )

                timesteps = torch.cat(
                    timestep_values,
                    dim=0,
                ).to(
                    device=device,
                    dtype=model.dtype,
                )

                model_outputs = model.dit(
                    sample=sample_list,
                    timestep_ratio=timesteps,
                    encoder_hidden_states=prompt_embeds,
                    encoder_attention_mask=(
                        prompt_attention_mask
                    ),
                    pooled_projections=(
                        pooled_prompt_embeds
                    ),
                )

                if len(model_outputs) != len(STAGES):
                    raise RuntimeError(
                        "Unexpected DiT output count: "
                        f"{len(model_outputs)}"
                    )

                predicted_velocity = model_outputs[
                    stage_index
                ]

                scheduler_timestep = scheduler.timesteps[
                    step_index
                ]

                current = scheduler.step(
                    model_output=predicted_velocity,
                    timestep=scheduler_timestep,
                    sample=current,
                ).prev_sample

                if (
                    step_index == 0
                    or step_index
                    == NUM_INFERENCE_STEPS - 1
                    or (step_index + 1) % 5 == 0
                ):
                    sigma_after = scheduler.sigmas[
                        step_index + 1
                    ].item()

                    print(
                        f"[DEBUG] stage={stage_index} "
                        f"step={step_index + 1}/"
                        f"{NUM_INFERENCE_STEPS} "
                        f"local_sigma={sigma_after:.6f} "
                        f"mean="
                        f"{current.float().mean().item():.6f} "
                        f"std="
                        f"{current.float().std().item():.6f}"
                    )

            return current

        # ==================================================
        # Stage 0: noisy low -> partial low endpoint
        # ==================================================
        stage0_start = noisy_pyramid[0]

        stage0_endpoint = integrate_stage(
            stage_index=0,
            start_latent=stage0_start,
        )

        stage0_end_sigma = float(end_sigmas[0])

        clean_low_hat = (
            stage0_endpoint
            - stage0_end_sigma * noisy_pyramid[0]
        ) / (1.0 - stage0_end_sigma)

        stage_placeholders[0] = stage0_endpoint

        print(
            "[METRIC] stage 0 clean estimate MSE: "
            f"{mse(clean_low_hat, clean_pyramid[0]):.6f}"
        )

        # ==================================================
        # Stage 1: connected medium start -> partial endpoint
        # ==================================================
        clean_low_up = upsample_to(
            clean_low_hat,
            noisy_pyramid[1],
        )

        stage1_start_sigma = float(start_sigmas[1])

        stage1_start = (
            stage1_start_sigma * noisy_pyramid[1]
            + (1.0 - stage1_start_sigma)
            * clean_low_up
        )

        stage_placeholders[1] = stage1_start

        stage1_endpoint = integrate_stage(
            stage_index=1,
            start_latent=stage1_start,
        )

        stage1_end_sigma = float(end_sigmas[1])

        clean_medium_hat = (
            stage1_endpoint
            - stage1_end_sigma * noisy_pyramid[1]
        ) / (1.0 - stage1_end_sigma)

        stage_placeholders[1] = stage1_endpoint

        print(
            "[METRIC] stage 1 clean estimate MSE: "
            f"{mse(clean_medium_hat, clean_pyramid[1]):.6f}"
        )

        # ==================================================
        # Stage 2: connected high start -> fully clean endpoint
        # ==================================================
        clean_medium_up = upsample_to(
            clean_medium_hat,
            noisy_pyramid[2],
        )

        stage2_start_sigma = float(start_sigmas[2])

        stage2_start = (
            stage2_start_sigma * noisy_pyramid[2]
            + (1.0 - stage2_start_sigma)
            * clean_medium_up
        )

        stage_placeholders[2] = stage2_start

        predicted_clean = integrate_stage(
            stage_index=2,
            start_latent=stage2_start,
        )

        # The training loss ignores padded positions. Force
        # those unconstrained positions back to zero before
        # evaluation, saving, and decoding.
        valid_mask_device = clean_mask.to(
            device=device,
            dtype=predicted_clean.dtype,
        )

        predicted_clean = (
            predicted_clean * valid_mask_device
        )

        if not torch.isfinite(predicted_clean).all():
            raise RuntimeError(
                "Prediction contains NaN or Inf."
            )

        output_path = (
            OUTPUT_DIR
            / f"{sample_id}_predicted_clean.pt"
        )

        save_object = {
            "pred_packed_audio": (
                predicted_clean.detach().cpu()
            ),
            "packed_audio": (
                predicted_clean.detach().cpu()
            ),
            "packed_audio_mask": noisy_mask.cpu(),
            "sample_id": sample_id,
            "inference_method": (
                "connected_coarse_to_fine_euler"
            ),
            "num_inference_steps_per_stage": (
                NUM_INFERENCE_STEPS
            ),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "source_metadata": noisy_metadata,
        }

        # Copy decoding metadata to the top level so the
        # timechunk decoder crops to the true latent and mel
        # lengths rather than using default dimensions.
        metadata_keys = (
            "sample_rate",
            "source_num_samples",
            "mel_shape",
            "original_mel_time",
            "mel_mean",
            "mel_std",
            "mel_vae_latent_shape",
            "latent_time",
            "padded_latent_time",
            "chunk_w",
            "packing_type",
        )

        for metadata_key in metadata_keys:
            if metadata_key in noisy_metadata:
                save_object[metadata_key] = (
                    noisy_metadata[metadata_key]
                )

        torch.save(save_object, output_path)

        predicted_cpu = predicted_clean.detach().cpu()

        print()
        print("[RESULT] Final latent evaluation")
        print(
            "  noisy vs clean MSE:      "
            f"{mse(noisy_full.cpu(), clean_full):.6f}"
        )
        print(
            "  predicted vs clean MSE:  "
            f"{mse(predicted_cpu, clean_full):.6f}"
        )
        print(
            "  noisy masked MSE:        "
            f"{masked_mse(noisy_full.cpu(), clean_full, clean_mask):.6f}"
        )
        print(
            "  predicted masked MSE:    "
            f"{masked_mse(predicted_cpu, clean_full, clean_mask):.6f}"
        )
        print(
            "  clean RMS:               "
            f"{rms(clean_full):.6f}"
        )
        print(
            "  noisy RMS:               "
            f"{rms(noisy_full.cpu()):.6f}"
        )
        print(
            "  predicted RMS:           "
            f"{rms(predicted_cpu):.6f}"
        )
        print(
            "  contains NaN:            "
            f"{torch.isnan(predicted_cpu).any().item()}"
        )
        print(
            "  contains Inf:            "
            f"{torch.isinf(predicted_cpu).any().item()}"
        )
        print(f"[INFO] Saved: {output_path}")

    print()
    print("[INFO] Connected denoising inference complete.")


if __name__ == "__main__":
    with torch.no_grad():
        main()
