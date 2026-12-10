import copy
import json
import os
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

import torch

from pyramid_dit import PyramidDiTForAudioGeneration


# CHECKPOINT_PATH = repo_root / "audio_checkpoints_bark_denoising/latest.pt"
CHECKPOINT_PATH = repo_root / "audio_checkpoints_bark_denoising_100epochs/latest.pt"
JSONL_PATH = repo_root / "finetune_data/bark/bark_denoising_training.jsonl"
# OUTPUT_DIR = repo_root / "finetune_data/bark/predicted_clean_bark_latents"
NUM_INFERENCE_STEPS = int(
    os.environ.get("BARK_DENOISE_STEPS", "28")
)
MAX_SAMPLES = int(
    os.environ.get("BARK_MAX_SAMPLES", "0")
)

OUTPUT_DIR = repo_root / (
    "finetune_data/bark/"
    f"predicted_clean_bark_latents_100epochs_"
    f"iterative_{NUM_INFERENCE_STEPS}steps"
)

MODEL_DTYPE = "bf16"
SAMPLE_RATIOS = [1, 1, 1]
STAGES = [1, 2, 4]


def load_packed_tensor(path):
    obj = torch.load(path, map_location="cpu")

    if isinstance(obj, dict):
        packed_audio = obj["packed_audio"]
        packed_audio_mask = obj.get("packed_audio_mask", torch.ones_like(packed_audio))
        metadata = obj
    else:
        packed_audio = obj
        packed_audio_mask = torch.ones_like(packed_audio)
        metadata = {}

    return packed_audio.float(), packed_audio_mask.float(), metadata


@torch.no_grad()
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    print(f"[INFO] Loaded rows: {len(rows)}")

    if MAX_SAMPLES > 0:
        rows = rows[:MAX_SAMPLES]
        print(
            f"[INFO] Limiting prediction to "
            f"{len(rows)} sample(s)."
        )

    print(
        f"[INFO] Euler inference steps: "
        f"{NUM_INFERENCE_STEPS}"
    )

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

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model.dit.load_state_dict(ckpt["dit"])
    print(f"[INFO] Loaded checkpoint: {CHECKPOINT_PATH}")

    model.dit.to(device)
    model.dit.eval()

    if model.text_encoder is not None:
        model.text_encoder.to(device)

    column_size = int(sum(SAMPLE_RATIOS))

    for row in rows:
        sample_id = row["sample_id"]
        noisy_path = row["noisy_packed_audio_latent"]

        noisy_packed_audio, noisy_mask, metadata = load_packed_tensor(noisy_path)

        # Training used batch size divisible by 3 because sample_ratios=[1,1,1].
        # For inference, repeat the same noisy sample 3 times so each pyramid stage has one column.
        noisy_batch = noisy_packed_audio.repeat(column_size, 1, 1, 1, 1).to(
            device=device,
            dtype=model.dtype,
        )

        text = [row.get("text", "Denoise the dog bark audio and recover the clean sound.")] * column_size

        batch_size = 1

        rand_idx = torch.zeros((column_size,), device=device, dtype=torch.bool)
        prompt_embeds, prompt_attention_mask, pooled_prompt_embeds = model.get_text_embeddings(
            text,
            rand_idx,
            device,
        )

        noisy_pyramid = model.get_pyramid_latent(
            noisy_batch,
            len(model.stages) - 1,
        )

        # ----------------------------------------------------
        # Iterative rectified-flow inference.
        #
        # Training used one complete noisy-to-clean path at each
        # pyramid resolution. Therefore, for Fix 2, each stage is
        # integrated independently using its own scheduler.
        # ----------------------------------------------------
        stage_latents = []
        stage_schedulers = []

        for stage_index in range(len(model.stages)):
            # Because noisy_batch contains one repeated copy for
            # each stage column, select the sample belonging to
            # this stage.
            stage_noisy = noisy_pyramid[stage_index][
                stage_index::column_size
            ].clone()

            stage_latents.append(stage_noisy)

            # Each stage needs its own scheduler because every
            # scheduler maintains its own sigma sequence and
            # internal step index.
            stage_scheduler = copy.deepcopy(model.scheduler)

            stage_scheduler.set_timesteps(
                num_inference_steps=NUM_INFERENCE_STEPS,
                stage_index=stage_index,
                device=device,
            )

            stage_schedulers.append(stage_scheduler)

        print(f"\n[INFO] Predicting sample: {sample_id}")

        for stage_index, latent in enumerate(stage_latents):
            print(
                f"[DEBUG] initial stage {stage_index}: "
                f"shape={tuple(latent.shape)}, "
                f"mean={latent.float().mean().item():.6f}, "
                f"std={latent.float().std().item():.6f}"
            )

        # Each scheduler has the same number of inference steps,
        # but its timestep values correspond to a different PF
        # stage range.
        for step_index in range(NUM_INFERENCE_STEPS):
            sample_list = [
                [stage_latent]
                for stage_latent in stage_latents
            ]

            timestep_values = []

            for stage_scheduler in stage_schedulers:
                timestep = stage_scheduler.timesteps[step_index]
                timestep_values.append(timestep.reshape(1))

            # One timestep value per stage/model prediction.
            timesteps = torch.cat(
                timestep_values,
                dim=0,
            ).to(
                device=device,
                dtype=model.dtype,
            )

            model_preds_list = model.dit(
                sample=sample_list,
                timestep_ratio=timesteps,
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=prompt_attention_mask,
                pooled_projections=pooled_prompt_embeds,
            )

            if len(model_preds_list) != len(stage_latents):
                raise RuntimeError(
                    "DiT output count does not match stage count: "
                    f"outputs={len(model_preds_list)}, "
                    f"stages={len(stage_latents)}"
                )

            next_stage_latents = []

            for stage_index, (
                stage_scheduler,
                current_latent,
                predicted_velocity,
            ) in enumerate(
                zip(
                    stage_schedulers,
                    stage_latents,
                    model_preds_list,
                )
            ):
                scheduler_timestep = (
                    stage_scheduler.timesteps[step_index]
                )

                # Euler rectified-flow update:
                #
                # x_next = x_current
                #          + (sigma_next - sigma)
                #            * predicted_velocity
                updated_latent = stage_scheduler.step(
                    model_output=predicted_velocity,
                    timestep=scheduler_timestep,
                    sample=current_latent,
                ).prev_sample

                next_stage_latents.append(updated_latent)

            stage_latents = next_stage_latents

            if (
                step_index == 0
                or step_index == NUM_INFERENCE_STEPS - 1
                or (step_index + 1) % 5 == 0
            ):
                fine_scheduler = stage_schedulers[-1]
                fine_latent = stage_latents[-1]

                sigma_after_step = fine_scheduler.sigmas[
                    step_index + 1
                ].item()

                print(
                    f"[DEBUG] step "
                    f"{step_index + 1}/"
                    f"{NUM_INFERENCE_STEPS}, "
                    f"fine_sigma={sigma_after_step:.6f}, "
                    f"fine_mean="
                    f"{fine_latent.float().mean().item():.6f}, "
                    f"fine_std="
                    f"{fine_latent.float().std().item():.6f}"
                )

        # The final integrated high-resolution latent is the
        # predicted clean packed audio latent.
        predicted_clean = stage_latents[-1]

        out_path = OUTPUT_DIR / f"{sample_id}_predicted_clean.pt"

        save_obj = {
            "pred_packed_audio": predicted_clean.detach().cpu(),
            "packed_audio": predicted_clean.detach().cpu(),
            "packed_audio_mask": noisy_mask.detach().cpu(),
            "sample_id": sample_id,
            "source_noisy_packed_audio_latent": noisy_path,
            "checkpoint": str(CHECKPOINT_PATH),
            "inference_method": (
                "iterative_euler_independent_multiscale"
            ),
            "num_inference_steps": NUM_INFERENCE_STEPS,
        }

        # Carry useful metadata forward if available.
        if isinstance(metadata, dict):
            for key in [
                "original_latent_time",
                "latent_time",
                "sample_rate",
                "mel_mean",
                "mel_std",
                "target_frames",
            ]:
                if key in metadata:
                    save_obj[key] = metadata[key]

        torch.save(save_obj, out_path)
        print(f"[INFO] Saved predicted clean latent: {out_path}")

    print("[INFO] Denoising prediction complete.")


if __name__ == "__main__":
    main()
