import os
import math
import torch
import torch.nn.functional as F

from collections import OrderedDict
from einops import rearrange
from typing import List, Optional
from accelerate import Accelerator

from diffusion_schedulers import PyramidFlowMatchEulerDiscreteScheduler
from trainer_misc import (
    get_rank,
)

from .mmdit_modules import (
    PyramidDiffusionMMDiT,
    SD3TextEncoderWithMask,
)

from .flux_modules import (
    PyramidFluxTransformer,
    FluxTextEncoderWithMask,
    VideoEncoderWithMask,
)


def compute_density_for_timestep_sampling(
    weighting_scheme: str,
    batch_size: int,
    logit_mean: float = None,
    logit_std: float = None,
    mode_scale: float = None,
):
    if weighting_scheme == "logit_normal":
        u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device="cpu")
        u = torch.nn.functional.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), device="cpu")
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
    else:
        u = torch.rand(size=(batch_size,), device="cpu")
    return u


def build_pyramid_dit(
    model_name: str,
    model_path: str,
    torch_dtype,
    use_flash_attn: bool,
    use_mixed_training: bool,
    interp_condition_pos: bool = True,
    use_gradient_checkpointing: bool = False,
    use_temporal_causal: bool = True,
    gradient_checkpointing_ratio: float = 0.6,
):
    model_dtype = torch.float32 if use_mixed_training else torch_dtype
    if model_name == "pyramid_flux":
        dit = PyramidFluxTransformer.from_pretrained(
            model_path,
            torch_dtype=model_dtype,
            use_gradient_checkpointing=use_gradient_checkpointing,
            gradient_checkpointing_ratio=gradient_checkpointing_ratio,
            use_flash_attn=use_flash_attn,
            use_temporal_causal=use_temporal_causal,
            interp_condition_pos=interp_condition_pos,
            axes_dims_rope=[16, 24, 24],
        )
    elif model_name == "pyramid_mmdit":
        dit = PyramidDiffusionMMDiT.from_pretrained(
            model_path,
            torch_dtype=model_dtype,
            use_gradient_checkpointing=use_gradient_checkpointing,
            gradient_checkpointing_ratio=gradient_checkpointing_ratio,
            use_flash_attn=use_flash_attn,
            use_t5_mask=True,
            add_temp_pos_embed=True,
            temp_pos_embed_type="rope",
            use_temporal_causal=use_temporal_causal,
            interp_condition_pos=interp_condition_pos,
        )
    else:
        raise NotImplementedError(
            "Unsupported DiT architecture, please set the model_name to `pyramid_flux` or `pyramid_mmdit`"
        )

    return dit


def build_text_encoder(
    model_name: str,
    model_path: str,
    torch_dtype,
    load_text_encoder: bool = True,
    use_video_encoder: bool = False,
):
    if load_text_encoder:
        if use_video_encoder:
            text_encoder = VideoEncoderWithMask(model_path, torch_dtype=torch_dtype, model_name=model_name)
        elif model_name == "pyramid_flux":
            text_encoder = FluxTextEncoderWithMask(model_path, torch_dtype=torch_dtype)
        elif model_name == "pyramid_mmdit":
            text_encoder = SD3TextEncoderWithMask(model_path, torch_dtype=torch_dtype)
        else:
            raise NotImplementedError(
                "Unsupported Text Encoder architecture, please set the model_name to `pyramid_flux` or `pyramid_mmdit`"
            )
    else:
        text_encoder = None

    return text_encoder


class PyramidDiTForAudioGeneration:
    """
    Audio training wrapper that follows the existing Pyramidal Flow training math as closely as possible.

    Key difference from the video pipeline:
    - input target is a prepacked audio latent already shaped like PF latent space
      e.g. [B, C, T, H, W] such as [B, 16, 16, 48, 80]
    - no video VAE encoding step is used here

    Everything else is intentionally kept close to the existing video training path:
    - same scheduler
    - same pyramid latent construction
    - same add_pyramid_noise logic
    - same rectified flow target = start_point - end_point
    - same text conditioning path
    - same MSE loss
    """

    def __init__(
        self,
        model_path,
        model_dtype="bf16",
        model_name="pyramid_mmdit",
        use_gradient_checkpointing=False,
        return_log=True,
        model_variant="diffusion_transformer_768p",
        timestep_shift=1.0,
        stage_range=[0, 1 / 3, 2 / 3, 1],
        sample_ratios=[1, 1, 1],
        scheduler_gamma=1 / 3,
        use_mixed_training=False,
        use_flash_attn=False,
        load_text_encoder=True,
        use_temporal_causal=True,
        corrupt_ratio=1 / 3,
        interp_condition_pos=True,
        stages=[1, 2, 4],
        gradient_checkpointing_ratio=0.6,
        use_video_encoder=False,
        **kwargs,
    ):
        super().__init__()

        if model_dtype == "bf16":
            torch_dtype = torch.bfloat16
        elif model_dtype == "fp16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        self.stages = stages
        self.sample_ratios = sample_ratios
        self.corrupt_ratio = corrupt_ratio
        self.return_log = return_log
        self.use_flash_attn = use_flash_attn
        self.model_name = model_name
        self.cfg_rate = 0.1
        self.load_text_encoder = load_text_encoder
        self.use_video_encoder = use_video_encoder

        dit_path = os.path.join(model_path, model_variant)

        self.dit = build_pyramid_dit(
            model_name,
            dit_path,
            torch_dtype,
            use_flash_attn=use_flash_attn,
            use_mixed_training=use_mixed_training,
            interp_condition_pos=interp_condition_pos,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_temporal_causal=use_temporal_causal,
            gradient_checkpointing_ratio=gradient_checkpointing_ratio,
        )

        self.text_encoder = build_text_encoder(
            model_name,
            model_path,
            torch_dtype,
            load_text_encoder=load_text_encoder,
            use_video_encoder=use_video_encoder,
        )

        self.scheduler = PyramidFlowMatchEulerDiscreteScheduler(
            shift=timestep_shift,
            stages=len(self.stages),
            stage_range=stage_range,
            gamma=scheduler_gamma,
        )
        print(
            f"The start sigmas and end sigmas of each stage is Start: {self.scheduler.start_sigmas}, "
            f"End: {self.scheduler.end_sigmas}, Ori_start: {self.scheduler.ori_start_sigmas}"
        )

    def load_checkpoint(self, checkpoint_path, model_key="model", **kwargs):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        dit_checkpoint = OrderedDict()
        for key in checkpoint:
            if key.startswith("text_encoder"):
                continue
            if key.startswith("dit"):
                new_key = key.split(".")
                new_key = ".".join(new_key[1:])
                dit_checkpoint[new_key] = checkpoint[key]
            else:
                dit_checkpoint[key] = checkpoint[key]

        load_result = self.dit.load_state_dict(dit_checkpoint, strict=True)
        print(f"Load checkpoint from {checkpoint_path}, load result: {load_result}")

    @torch.no_grad()
    def get_pyramid_latent(self, x, stage_num):
        """
        Exact same spatial pyramid construction as the existing video pipeline.
        Input is already a PF-shaped latent tensor: [B, C, T, H, W]
        Output is [low_res, mid_res, high_res]
        """
        latent_list = [x]

        temp, height, width = x.shape[-3], x.shape[-2], x.shape[-1]
        for _ in range(stage_num):
            height //= 2
            width //= 2
            x = rearrange(x, "b c t h w -> (b t) c h w")
            x = F.interpolate(x, size=(height, width), mode="bilinear")
            x = rearrange(x, "(b t) c h w -> b c t h w", t=temp)
            latent_list.append(x)

        latent_list = list(reversed(latent_list))
        return latent_list

    def get_pyramid_mask(self, mask, stage_num):
        """
        Construct low-, medium-, and high-resolution masks.

        Unlike audio latents, masks use nearest-neighbor
        resizing so valid/padded positions remain binary.
        """

        mask = mask.float()
        mask_list = [mask]

        temporal_length = mask.shape[-3]
        height = mask.shape[-2]
        width = mask.shape[-1]

        for _ in range(stage_num):
            height //= 2
            width //= 2

            mask = rearrange(
                mask,
                "b c t h w -> (b t) c h w",
            )

            mask = F.interpolate(
                mask,
                size=(height, width),
                mode="nearest",
            )

            mask = rearrange(
                mask,
                "(b t) c h w -> b c t h w",
                t=temporal_length,
            )

            mask_list.append(mask)

        return list(reversed(mask_list))


    @torch.no_grad()
    def add_pyramid_noise(self, latents_list, sample_ratios=[1, 1, 1]):
        """
        Copied as closely as possible from the current video pipeline.
        This is the existing PF rectified-flow training target construction.
        """
        noise = torch.randn_like(latents_list[-1])
        device = noise.device
        dtype = latents_list[-1].dtype
        t = noise.shape[2]

        stages = len(self.stages)
        tot_samples = noise.shape[0]
        assert tot_samples % int(sum(sample_ratios)) == 0
        assert stages == len(sample_ratios)

        height, width = noise.shape[-2], noise.shape[-1]
        noise_list = [noise]
        cur_noise = noise
        for _ in range(stages - 1):
            height //= 2
            width //= 2
            cur_noise = rearrange(cur_noise, "b c t h w -> (b t) c h w")
            cur_noise = F.interpolate(cur_noise, size=(height, width), mode="bilinear") * 2
            cur_noise = rearrange(cur_noise, "(b t) c h w -> b c t h w", t=t)
            noise_list.append(cur_noise)

        noise_list = list(reversed(noise_list))

        batch_size = tot_samples // int(sum(sample_ratios))
        column_size = int(sum(sample_ratios))

        column_to_stage = {}
        i_sum = 0
        for i_s, column_num in enumerate(sample_ratios):
            for index in range(i_sum, i_sum + column_num):
                column_to_stage[index] = i_s
            i_sum += column_num

        noisy_latents_list = []
        ratios_list = []
        targets_list = []
        timesteps_list = []
        training_steps = self.scheduler.config.num_train_timesteps

        for index in range(column_size):
            i_s = column_to_stage[index]
            clean_latent = latents_list[i_s][index::column_size]
            last_clean_latent = None if i_s == 0 else latents_list[i_s - 1][index::column_size]
            start_sigma = self.scheduler.start_sigmas[i_s]
            end_sigma = self.scheduler.end_sigmas[i_s]

            if i_s == 0:
                start_point = noise_list[i_s][index::column_size]
            else:
                last_clean_latent = rearrange(last_clean_latent, "b c t h w -> (b t) c h w")
                last_clean_latent = F.interpolate(
                    last_clean_latent,
                    size=(last_clean_latent.shape[-2] * 2, last_clean_latent.shape[-1] * 2),
                    mode="nearest",
                )
                last_clean_latent = rearrange(last_clean_latent, "(b t) c h w -> b c t h w", t=t)
                start_point = start_sigma * noise_list[i_s][index::column_size] + (1 - start_sigma) * last_clean_latent

            if i_s == stages - 1:
                end_point = clean_latent
            else:
                end_point = end_sigma * noise_list[i_s][index::column_size] + (1 - end_sigma) * clean_latent

            u = compute_density_for_timestep_sampling(
                weighting_scheme="random",
                batch_size=batch_size,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )

            indices = (u * training_steps).long()
            indices = indices.clamp(0, training_steps - 1)
            timesteps = self.scheduler.timesteps_per_stage[i_s][indices].to(device=device)
            ratios = self.scheduler.sigmas_per_stage[i_s][indices].to(device=device)

            while len(ratios.shape) < start_point.ndim:
                ratios = ratios.unsqueeze(-1)

            noisy_latents = ratios * start_point + (1 - ratios) * end_point

            noisy_latents_list.append([noisy_latents.to(dtype)])
            ratios_list.append(ratios.to(dtype))
            timesteps_list.append(timesteps.to(dtype))
            targets_list.append(start_point - end_point)

        return noisy_latents_list, ratios_list, timesteps_list, targets_list

    @torch.no_grad()
    def add_pyramid_denoising_path(
        self,
        clean_latents_list,
        noisy_latents_list,
        sample_ratios=[1, 1, 1],
    ):
        """
        Connected coarse-to-fine denoising path.

        This follows the spatial Pyramid Flow start/end
        construction, but replaces random Gaussian noise with
        the observed noisy-audio latent pyramid.

        Stage 0:
            noisy low resolution
            -> partially cleaned low resolution

        Later stages:
            noisy current resolution
            + upsampled clean previous resolution
            -> partially/finally cleaned current resolution

        The final stage ends at the clean high-resolution latent.

        The flow target keeps the original PF sign:
            target = start_point - end_point
        """

        device = clean_latents_list[-1].device
        dtype = clean_latents_list[-1].dtype

        stages = len(self.stages)
        tot_samples = clean_latents_list[-1].shape[0]

        if len(clean_latents_list) != stages:
            raise ValueError(
                "Clean pyramid stage count mismatch: "
                f"expected={stages}, "
                f"got={len(clean_latents_list)}"
            )

        if len(noisy_latents_list) != stages:
            raise ValueError(
                "Noisy pyramid stage count mismatch: "
                f"expected={stages}, "
                f"got={len(noisy_latents_list)}"
            )

        if tot_samples % int(sum(sample_ratios)) != 0:
            raise ValueError(
                "Repeated batch size must be divisible by "
                "sum(sample_ratios): "
                f"batch={tot_samples}, "
                f"sample_ratios={sample_ratios}"
            )

        if stages != len(sample_ratios):
            raise ValueError(
                "Stage/sample-ratio mismatch: "
                f"stages={stages}, "
                f"sample_ratios={sample_ratios}"
            )

        batch_size = (
            tot_samples // int(sum(sample_ratios))
        )
        column_size = int(sum(sample_ratios))

        column_to_stage = {}
        running_column = 0

        for stage_index, column_count in enumerate(
            sample_ratios
        ):
            for column_index in range(
                running_column,
                running_column + column_count,
            ):
                column_to_stage[column_index] = stage_index

            running_column += column_count

        denoising_inputs_list = []
        ratios_list = []
        targets_list = []
        timesteps_list = []

        training_steps = (
            self.scheduler.config.num_train_timesteps
        )

        for column_index in range(column_size):
            stage_index = column_to_stage[column_index]

            clean_latent = clean_latents_list[
                stage_index
            ][column_index::column_size]

            noisy_latent = noisy_latents_list[
                stage_index
            ][column_index::column_size]

            start_sigma = self.scheduler.start_sigmas[
                stage_index
            ]
            end_sigma = self.scheduler.end_sigmas[
                stage_index
            ]

            # ----------------------------------------------
            # Construct the connected stage start.
            # ----------------------------------------------
            if stage_index == 0:
                # The complete path begins at the observed
                # noisy low-resolution audio latent.
                start_point = noisy_latent
            else:
                previous_clean_latent = clean_latents_list[
                    stage_index - 1
                ][column_index::column_size]

                temporal_length = (
                    previous_clean_latent.shape[2]
                )

                previous_clean_latent = rearrange(
                    previous_clean_latent,
                    "b c t h w -> (b t) c h w",
                )

                previous_clean_latent = F.interpolate(
                    previous_clean_latent,
                    size=(
                        previous_clean_latent.shape[-2] * 2,
                        previous_clean_latent.shape[-1] * 2,
                    ),
                    mode="nearest",
                )

                previous_clean_latent = rearrange(
                    previous_clean_latent,
                    "(b t) c h w -> b c t h w",
                    t=temporal_length,
                )

                # Same structure as original PF:
                # current-resolution noisy information
                # plus previous-resolution clean structure.
                start_point = (
                    start_sigma * noisy_latent
                    + (1 - start_sigma)
                    * previous_clean_latent
                )

            # ----------------------------------------------
            # Construct the connected stage endpoint.
            # ----------------------------------------------
            if stage_index == stages - 1:
                # Only the final/high-resolution stage ends
                # at the completely clean audio latent.
                end_point = clean_latent
            else:
                # Earlier stages end at partially cleaned
                # latent states.
                end_point = (
                    end_sigma * noisy_latent
                    + (1 - end_sigma) * clean_latent
                )

            # Sample a local position inside this PF stage.
            u = compute_density_for_timestep_sampling(
                weighting_scheme="random",
                batch_size=batch_size,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )

            indices = (
                u * training_steps
            ).long()

            indices = indices.clamp(
                0,
                training_steps - 1,
            )

            timesteps = self.scheduler.timesteps_per_stage[
                stage_index
            ][indices].to(device=device)

            ratios = self.scheduler.sigmas_per_stage[
                stage_index
            ][indices].to(device=device)

            while ratios.ndim < start_point.ndim:
                ratios = ratios.unsqueeze(-1)

            denoising_input = (
                ratios * start_point
                + (1 - ratios) * end_point
            )

            target = start_point - end_point

            denoising_inputs_list.append(
                [denoising_input.to(dtype)]
            )
            ratios_list.append(ratios.to(dtype))
            timesteps_list.append(timesteps.to(dtype))
            targets_list.append(target.to(dtype))

        return (
            denoising_inputs_list,
            ratios_list,
            timesteps_list,
            targets_list,
        )

    @torch.no_grad()
    def get_audio_latent(self, packed_audio, use_temporal_pyramid=False):
        """
        packed_audio should already be PF-compatible latent space, e.g. [B, C, T, H, W].

        For your first audio experiment, we follow the non-temporal path exactly.
        Temporal pyramid / autoregressive conditioning can be added later if needed.
        """
        if packed_audio.ndim != 5:
            raise ValueError(
                f"Expected packed_audio with shape [B, C, T, H, W], got {tuple(packed_audio.shape)}"
            )

        print("\n[DEBUG] packed_audio input shape:", tuple(packed_audio.shape))

        # NOTE:
        # For smoke tests we may run with stages=[1] to keep only the coarsest stage and
        # reduce attention memory. For full-quality training, restore the multi-stage
        # setup (for example stages=[1, 2, 4] with sample_ratios=[1, 1, 1]).
        latent_list = self.get_pyramid_latent(packed_audio, len(self.stages) - 1)

        for i, latent in enumerate(latent_list):
            print(f"[DEBUG] pyramid latent stage {i} shape: {tuple(latent.shape)}")

        if use_temporal_pyramid:
            raise NotImplementedError(
                "Temporal pyramid audio training is not added yet. Start with use_temporal_pyramid=False."
            )

        noisy_latents_list, ratios_list, timesteps_list, targets_list = self.add_pyramid_noise(
            latent_list,
            self.sample_ratios,
        )

        for i, stage_inputs in enumerate(noisy_latents_list):
            for j, x in enumerate(stage_inputs):
                print(f"[DEBUG] noisy_latents_list[{i}][{j}] shape: {tuple(x.shape)}")
        for i, tgt in enumerate(targets_list):
            print(f"[DEBUG] targets_list[{i}] shape: {tuple(tgt.shape)}")

        return noisy_latents_list, ratios_list, timesteps_list, targets_list
    
    @torch.no_grad()
    def get_audio_denoising_from_prebuilt_pyramid(
        self,
        clean_pyramid,
        noisy_pyramid,
    ):
        """
        Paired denoising using a pyramid that was constructed
        explicitly in mel space BEFORE PF packing.

        Expected order:
            stage 0 = coarse
            stage 1 = medium
            stage 2 = fine

        Each stage must already have PF shape:
            [B, C, T, H, W]
        """

        stages = len(self.stages)

        if len(clean_pyramid) != stages:
            raise ValueError(
                "Clean pyramid stage count mismatch: "
                f"expected={stages}, "
                f"got={len(clean_pyramid)}"
            )

        if len(noisy_pyramid) != stages:
            raise ValueError(
                "Noisy pyramid stage count mismatch: "
                f"expected={stages}, "
                f"got={len(noisy_pyramid)}"
            )

        for i in range(stages):

            clean_stage = clean_pyramid[i]
            noisy_stage = noisy_pyramid[i]

            if clean_stage.ndim != 5:
                raise ValueError(
                    f"Clean stage {i} must be "
                    "[B,C,T,H,W], got "
                    f"{tuple(clean_stage.shape)}"
                )

            if noisy_stage.ndim != 5:
                raise ValueError(
                    f"Noisy stage {i} must be "
                    "[B,C,T,H,W], got "
                    f"{tuple(noisy_stage.shape)}"
                )

            if clean_stage.shape != noisy_stage.shape:
                raise ValueError(
                    f"Stage {i} clean/noisy mismatch: "
                    f"clean={tuple(clean_stage.shape)}, "
                    f"noisy={tuple(noisy_stage.shape)}"
                )

        print(
            "\n[DEBUG] Using PREBUILT "
            "mel-space pyramid"
        )

        for i in range(stages):
            print(
                f"[DEBUG] stage {i} "
                f"clean={tuple(clean_pyramid[i].shape)} "
                f"noisy={tuple(noisy_pyramid[i].shape)}"
            )

        return self.add_pyramid_denoising_path(
            clean_pyramid,
            noisy_pyramid,
            self.sample_ratios,
        )
    
    @torch.no_grad()
    def get_audio_denoising_latent(
        self,
        clean_packed_audio,
        noisy_packed_audio,
        use_temporal_pyramid=False,):
        """
        Build pyramid latents for paired denoising:
            noisy packed audio latent -> clean packed audio latent
        """
        if clean_packed_audio.ndim != 5:
            raise ValueError(
                f"Expected clean_packed_audio with shape [B, C, T, H, W], "
                f"got {tuple(clean_packed_audio.shape)}"
            )

        if noisy_packed_audio.ndim != 5:
            raise ValueError(
                f"Expected noisy_packed_audio with shape [B, C, T, H, W], "
                f"got {tuple(noisy_packed_audio.shape)}"
            )

        if clean_packed_audio.shape != noisy_packed_audio.shape:
            raise ValueError(
                f"Clean/noisy shape mismatch: "
                f"clean={tuple(clean_packed_audio.shape)}, "
                f"noisy={tuple(noisy_packed_audio.shape)}"
            )

        print("\n[DEBUG] clean_packed_audio shape:", tuple(clean_packed_audio.shape))
        print("[DEBUG] noisy_packed_audio shape:", tuple(noisy_packed_audio.shape))

        clean_latent_list = self.get_pyramid_latent(
            clean_packed_audio,
            len(self.stages) - 1,
        )
        noisy_latent_list = self.get_pyramid_latent(
            noisy_packed_audio,
            len(self.stages) - 1,
        )

        for i, latent in enumerate(clean_latent_list):
            print(f"[DEBUG] clean pyramid stage {i} shape: {tuple(latent.shape)}")
        for i, latent in enumerate(noisy_latent_list):
            print(f"[DEBUG] noisy pyramid stage {i} shape: {tuple(latent.shape)}")

        if use_temporal_pyramid:
            raise NotImplementedError(
                "Temporal pyramid denoising is not added yet. "
                "Start with use_temporal_pyramid=False."
            )

        noisy_inputs_list, ratios_list, timesteps_list, targets_list = (
            self.add_pyramid_denoising_path(
                clean_latent_list,
                noisy_latent_list,
                self.sample_ratios,
            )
        )

        for i, stage_inputs in enumerate(noisy_inputs_list):
            for j, x in enumerate(stage_inputs):
                print(f"[DEBUG] denoising_inputs_list[{i}][{j}] shape: {tuple(x.shape)}")
        for i, tgt in enumerate(targets_list):
            print(f"[DEBUG] denoising targets_list[{i}] shape: {tuple(tgt.shape)}")

        return noisy_inputs_list, ratios_list, timesteps_list, targets_list

    @torch.no_grad()
    def get_text_embeddings(self, text_or_video, rand_idx, device):
        if self.load_text_encoder:
            if self.use_video_encoder:
                batch_size = len(text_or_video) if isinstance(text_or_video, list) else text_or_video.shape[0]
                for idx in range(batch_size):
                    if rand_idx[idx].item():
                        if isinstance(text_or_video, list):
                            text_or_video[idx] = torch.zeros_like(text_or_video[idx])
                        else:
                            text_or_video[idx] = torch.zeros_like(text_or_video[idx])
                return self.text_encoder(text_or_video, device)
            else:
                batch_size = len(text_or_video)
                for idx in range(batch_size):
                    if rand_idx[idx].item():
                        text_or_video[idx] = ""
                return self.text_encoder(text_or_video, device)
        else:
            batch_size = len(text_or_video["prompt_embeds"])
            for idx in range(batch_size):
                if rand_idx[idx].item():
                    text_or_video["prompt_embeds"][idx] = self.null_text_embeds["prompt_embed"].to(device)
                    text_or_video["prompt_attention_mask"][idx] = self.null_text_embeds["prompt_attention_mask"].to(device)
                    text_or_video["pooled_prompt_embeds"][idx] = self.null_text_embeds["pooled_prompt_embed"].to(device)

            return (
                text_or_video["prompt_embeds"],
                text_or_video["prompt_attention_mask"],
                text_or_video["pooled_prompt_embeds"],
            )

    def calculate_loss(
        self,
        model_preds_list,
        targets_list,
        mask_list: Optional[List[torch.Tensor]] = None,
    ):
        """
        Rectified-flow MSE.

        When a mask is supplied, normalize by the number of
        valid elements rather than by the full padded tensor.
        """

        if len(model_preds_list) != len(targets_list):
            raise ValueError(
                "Prediction/target count mismatch: "
                f"{len(model_preds_list)} vs "
                f"{len(targets_list)}"
            )

        if mask_list is None:
            mask_list = [None] * len(targets_list)

        if len(mask_list) != len(targets_list):
            raise ValueError(
                "Mask/target count mismatch: "
                f"{len(mask_list)} vs "
                f"{len(targets_list)}"
            )

        loss_list = []

        for model_pred, target, mask in zip(
            model_preds_list,
            targets_list,
            mask_list,
        ):
            squared_error = (
                model_pred.float() - target.float()
            ) ** 2

            if mask is None:
                sample_loss = squared_error.flatten(1).mean(
                    dim=1
                )
            else:
                loss_weight = mask.to(
                    device=target.device,
                    dtype=torch.float32,
                )

                if loss_weight.shape != target.shape:
                    raise ValueError(
                        "Mask shape must match target shape: "
                        f"mask={tuple(loss_weight.shape)}, "
                        f"target={tuple(target.shape)}"
                    )

                numerator = (
                    squared_error * loss_weight
                ).flatten(1).sum(dim=1)

                denominator = (
                    loss_weight.flatten(1).sum(dim=1)
                )

                if torch.any(denominator <= 0):
                    raise ValueError(
                        "At least one sample has no valid "
                        "mask elements."
                    )

                sample_loss = numerator / denominator

            loss_list.append(sample_loss)

        diffusion_loss = torch.cat(
            loss_list,
            dim=0,
        ).mean()

        if self.return_log:
            return diffusion_loss, {
                "train/loss": diffusion_loss.detach()
            }

        return diffusion_loss, {}


    def __call__(
        self,
        packed_audio,
        text,
        packed_audio_mask=None,
        noisy_packed_audio=None,
        use_temporal_pyramid=False,
        accelerator: Accelerator = None,
        return_outputs=False,
    ):
        """
        Args:
            packed_audio: PF-shaped packed audio latent [B, C, T, H, W]
            text: list[str] or precomputed text embedding package
            packed_audio_mask: optional PF-shaped mask [B, C, T, H, W]
        """
        if packed_audio.ndim != 5:
            raise ValueError(
                f"Expected packed_audio with shape [B, C, T, H, W], got {tuple(packed_audio.shape)}"
            )

        # device = packed_audio.device
        device = packed_audio.device
        if self.text_encoder is not None:
            self.text_encoder = self.text_encoder.to(device)

        self.dit = self.dit.to(device)

        packed_audio = packed_audio.to(device=device, dtype=self.dtype)

        if noisy_packed_audio is not None:
            noisy_packed_audio = noisy_packed_audio.to(device=device, dtype=self.dtype)

        if packed_audio_mask is not None:
            packed_audio_mask = packed_audio_mask.to(device=device, dtype=self.dtype)

        with torch.no_grad(), accelerator.autocast():
            batch_size = len(packed_audio)
            rand_idx = torch.rand((batch_size,), device=device) <= self.cfg_rate
            conditioning_input = text
            prompt_embeds, prompt_attention_mask, pooled_prompt_embeds = self.get_text_embeddings(
                conditioning_input,
                rand_idx,
                device,
            )

            if noisy_packed_audio is None:
                # Old behavior:
                # random latent flow noise -> clean packed audio latent
                noisy_latents_list, ratios_list, timesteps_list, targets_list = self.get_audio_latent(
                    packed_audio,
                    use_temporal_pyramid=use_temporal_pyramid,
                )
            else:
                # New denoising behavior:
                # noisy packed audio latent -> clean packed audio latent
                noisy_latents_list, ratios_list, timesteps_list, targets_list = (
                    self.get_audio_denoising_latent(
                        clean_packed_audio=packed_audio,
                        noisy_packed_audio=noisy_packed_audio,
                        use_temporal_pyramid=use_temporal_pyramid,
                    )
                )

        timesteps = torch.cat([timestep.unsqueeze(-1) for timestep in timesteps_list], dim=-1)
        timesteps = timesteps.reshape(-1)

        assert timesteps.shape[0] == prompt_embeds.shape[0]

        print("\n[DEBUG] prompt_embeds shape:", tuple(prompt_embeds.shape))
        print("[DEBUG] prompt_attention_mask shape:", tuple(prompt_attention_mask.shape))
        print("[DEBUG] pooled_prompt_embeds shape:", tuple(pooled_prompt_embeds.shape))
        print("[DEBUG] timesteps shape:", tuple(timesteps.shape))

        for i, stage_inputs in enumerate(noisy_latents_list):
            for j, x in enumerate(stage_inputs):
                print(f"[DEBUG] DIT sample stage {i}, item {j} shape: {tuple(x.shape)}, dtype={x.dtype}, device={x.device}")

        model_preds_list = self.dit(
            sample=noisy_latents_list,
            timestep_ratio=timesteps,
            encoder_hidden_states=prompt_embeds,
            encoder_attention_mask=prompt_attention_mask,
            pooled_projections=pooled_prompt_embeds,
        )

        mask_list = None
        if packed_audio_mask is not None:
            if packed_audio_mask.ndim != 5:
                raise ValueError(
                    f"Expected packed_audio_mask with shape [B, C, T, H, W], got {tuple(packed_audio_mask.shape)}"
                )

            pyramid_masks = self.get_pyramid_mask(packed_audio_mask, len(self.stages) - 1)
            column_size = int(sum(self.sample_ratios))
            mask_list = []
            for index in range(column_size):
                stage_index = 0
                running = 0
                for i_s, column_num in enumerate(self.sample_ratios):
                    if running <= index < running + column_num:
                        stage_index = i_s
                        break
                    running += column_num
                stage_mask = pyramid_masks[stage_index][index::column_size]
                mask_list.append(stage_mask)

        loss, log = self.calculate_loss(model_preds_list, targets_list, mask_list=mask_list)

        if return_outputs:
            return loss, log, {
                "model_preds_list": model_preds_list,
                "noisy_latents_list": noisy_latents_list,
                "ratios_list": ratios_list,
                "targets_list": targets_list,
            }

        return loss, log

    @property
    def device(self):
        return next(self.dit.parameters()).device

    @property
    def dtype(self):
        return next(self.dit.parameters()).dtype
