"""Frozen models and existing paired data for the four follow-up protocols."""
import copy
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP / 'single_scale_flow_comparison'))
from experiment_common import pack, pack_mask

CHECKPOINTS = {
    'pf': ROOT / 'audio_checkpoints_idmt_directmel_full/best.pt',
    'flowse': EXP / 'single_scale_flow_comparison/flowse/checkpoints/best.pt',
    'cnn': EXP / '04_denoising_autoencoder/best.pt',
}


def classifier_model():
    # Avoid the generic module name 'model', also used by official FlowSE.
    spec = importlib.util.spec_from_file_location('followup_cnn_tcn', EXP / 'cnn_tcn_classifier/model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StateCNN()


class CNNDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.GELU(),
            nn.Conv2d(32,64,3,padding=1),nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.GELU(),
            nn.Conv2d(64,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,3,padding=1))

    def forward(self, x): return x + self.net(x)


def make_infer(kind, checkpoint=None):
    path = Path(checkpoint) if checkpoint else CHECKPOINTS[kind]
    if kind == 'pf':
        import benchmark_resources as benchmark
        original = benchmark.pf_components
        with patch.object(benchmark, 'pf_components', lambda model, ignored: original(model, path)):
            return benchmark.make_three()
    if kind == 'cnn':
        model = CNNDenoiser().cuda().eval()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        return lambda x: model(x[:, None])[:, 0]
    sys.path.insert(0, str(EXP / 'single_scale_flow_comparison/flowse'))
    from flowse_idmt import build_model, no_transcript
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    arch = checkpoint['architecture']
    model = build_model(arch['dim'], arch['depth'], arch['heads'], checkpoint_activations=False).cuda().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    text = no_transcript(1, torch.device('cuda'))
    def infer(x):
        result, _ = model.sample(cond=x.transpose(1,2).contiguous(), text=text, steps=24,
                                 cfg_strength=0.0, drop_text=False)
        return result.transpose(1,2).float()
    return infer
