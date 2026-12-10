import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

import torch

from pyramid_dit import PyramidDiTForAudioGeneration


# CHECKPOINT_PATH = repo_root / "audio_checkpoints_bark_denoising/latest.pt"
# CHECKPOINT_PATH = repo_root / "audio_checkpoints_bark_denoising_100epochs/latest.pt"
CHECKPOINT_PATH = repo_root / "audio_checkpoints_bark_denoising_one_sample/latest.pt"
# JSONL_PATH = repo_root / "finetune_data/bark/bark_denoising_training.jsonl"
JSONL_PATH = repo_root / "finetune_data/bark/debug/bark_denoising_one_sample.jsonl"
# OUTPUT_DIR = repo_root / "finetune_data/bark/predicted_clean_bark_latents"
OUTPUT_DIR = repo_root / "finetune_data/bark/debug/predicted_clean_bark_latents_one_sample_sign_test"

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

        sample_list = []
        timesteps_list = []

        training_steps = model.scheduler.config.num_train_timesteps

        # Build one denoising input per stage.
        # We choose the timestep whose ratio is closest to 1, meaning closest to the noisy start.
        for stage_index in range(len(model.stages)):
            stage_noisy = noisy_pyramid[stage_index][stage_index::column_size]

            ratios_for_stage = model.scheduler.sigmas_per_stage[stage_index]
            timestep_for_stage = model.scheduler.timesteps_per_stage[stage_index]

            best_index = torch.argmax(ratios_for_stage).long()
            timestep = timestep_for_stage[best_index].to(device=device)

            sample_list.append([stage_noisy])
            timesteps_list.append(timestep.reshape(1))

        timesteps = torch.cat(timesteps_list, dim=0).to(device=device, dtype=model.dtype)

        print(f"\n[INFO] Predicting sample: {sample_id}")
        for i, s in enumerate(sample_list):
            print(f"[DEBUG] inference sample stage {i}: {tuple(s[0].shape)}")
        print(f"[DEBUG] inference timesteps: {tuple(timesteps.shape)}")

        model_preds_list = model.dit(
            sample=sample_list,
            timestep_ratio=timesteps,
            encoder_hidden_states=prompt_embeds,
            encoder_attention_mask=prompt_attention_mask,
            pooled_projections=pooled_prompt_embeds,
        )

        # Finest stage is last stage.
        noisy_fine = noisy_pyramid[-1][-1::column_size]
        predicted_target = model_preds_list[-1]

        # Training target was noisy - clean.
        # Therefore clean = noisy - predicted_target.
        # predicted_clean = noisy_fine - predicted_target
        predicted_clean_minus = noisy_fine - predicted_target
        predicted_clean_plus = noisy_fine + predicted_target

        out_path_minus = OUTPUT_DIR / f"{sample_id}_predicted_clean_minus.pt"
        out_path_plus = OUTPUT_DIR / f"{sample_id}_predicted_clean_plus.pt"

        base_save_obj = {
            "packed_audio_mask": noisy_mask.detach().cpu(),
            "sample_id": sample_id,
            "source_noisy_packed_audio_latent": noisy_path,
            "checkpoint": str(CHECKPOINT_PATH),
        }

        save_obj_minus = dict(base_save_obj)
        save_obj_minus["pred_packed_audio"] = predicted_clean_minus.detach().cpu()
        save_obj_minus["packed_audio"] = predicted_clean_minus.detach().cpu()
        save_obj_minus["prediction_rule"] = "noisy_minus_predicted_target"

        save_obj_plus = dict(base_save_obj)
        save_obj_plus["pred_packed_audio"] = predicted_clean_plus.detach().cpu()
        save_obj_plus["packed_audio"] = predicted_clean_plus.detach().cpu()
        save_obj_plus["prediction_rule"] = "noisy_plus_predicted_target"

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
                    save_obj_minus[key] = metadata[key]
                    save_obj_plus[key] = metadata[key]

        torch.save(save_obj_minus, out_path_minus)
        torch.save(save_obj_plus, out_path_plus)

        print(f"[INFO] Saved minus prediction: {out_path_minus}")
        print(f"[INFO] Saved plus prediction: {out_path_plus}")
        print(f"[INFO] Saved predicted clean latent: {out_path}")

    print("[INFO] Denoising prediction complete.")


if __name__ == "__main__":
    main()
