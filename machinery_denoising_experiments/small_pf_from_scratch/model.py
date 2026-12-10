"""Small randomly initialized PF transformer, with the existing audio wrapper."""
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'machinery_denoising_experiments/single_scale_flow_comparison'))

from pyramid_dit import pyramid_dit_for_audio_gen_pipeline as pipeline
from pyramid_dit.flux_modules.modeling_pyramid_flux import PyramidFluxTransformer

ARCH = dict(in_channels=64, num_layers=4, num_single_layers=8,
            attention_head_dim=64, num_attention_heads=12,
            joint_attention_dim=4096, pooled_projection_dim=768,
            axes_dims_rope=[16, 24, 24], use_temporal_causal=True,
            interp_condition_pos=True)


def make_model(variant, gradient_checkpointing=False):
    if variant not in ('single', 'pyramid'):
        raise ValueError(variant)

    def random_transformer(*args, **kwargs):
        return PyramidFluxTransformer(**ARCH, use_gradient_checkpointing=gradient_checkpointing)

    # Patch only the construction call: no original or fine-tuned DiT weights load.
    # The existing frozen pretrained text encoder is retained for the fixed prompt.
    schedule = (dict(stages=[1], sample_ratios=[1], stage_range=[0, 1])
                if variant == 'single' else
                dict(stages=[1, 2, 4], sample_ratios=[1, 1, 1]))
    with patch.object(pipeline, 'build_pyramid_dit', random_transformer):
        return pipeline.PyramidDiTForAudioGeneration(
            model_path=str(ROOT / 'pyramid_flow_model'), model_dtype='bf16',
            model_name='pyramid_flux', load_text_encoder=True,
            use_video_encoder=False, use_gradient_checkpointing=gradient_checkpointing,
            **schedule)
