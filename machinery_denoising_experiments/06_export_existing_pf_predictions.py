"""
Experiment helper: standardize EXISTING PF predictions into [128,259]
normalized log-mel .npy files so downstream comparisons can use them.

Supported tensor shapes include:
  [128,259]
  [1,128,259]
  [16,32,72]
  [1,16,32,72]
  [1,16,1,32,72]

For packed PF tensors, pixel_shuffle(4) reverses the original lossless
pixel_unshuffle(4), then the padded 288 frames are cropped back to 259.

The script first looks for a prediction-path column in PF_TEST_RESULTS. If
none exists, it searches PF_PREDICTION_DIR for .npy/.pt/.pth files and only
proceeds if it can find exactly 159 plausible files.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import OUTPUT_ROOT,PF_TEST_RESULTS,PF_PREDICTION_DIR

outdir=OUTPUT_ROOT/'pf_export/norm_mel'; outdir.mkdir(parents=True,exist_ok=True)

def extract_tensor(obj):
    if torch.is_tensor(obj): return obj.detach().cpu()
    if isinstance(obj,np.ndarray): return torch.from_numpy(obj)
    if isinstance(obj,dict):
        preferred=['prediction','pred','output','sample','x','denoised','mel']
        for k in preferred:
            if k in obj:
                try: return extract_tensor(obj[k])
                except Exception: pass
        for v in obj.values():
            try:
                t=extract_tensor(v)
                if t is not None: return t
            except Exception: pass
    raise ValueError('No tensor-like prediction found')

def to_norm_mel(t):
    t=extract_tensor(t).float()
    while t.ndim>4 and t.shape[0]==1: t=t.squeeze(0)
    # Direct mel cases.
    if t.ndim==2 and tuple(t.shape)==(128,259): return t.numpy()
    if t.ndim==3 and t.shape[0]==1 and tuple(t.shape[1:])==(128,259): return t[0].numpy()
    # Packed cases: reduce singleton video/time dimension if present.
    t=t.squeeze()
    if t.ndim==3 and tuple(t.shape)==(16,32,72):
        x=t.unsqueeze(0)  # [1,16,32,72]
        mel=F.pixel_shuffle(x,4)[0,0,:,:259]
        return mel.numpy()
    if t.ndim==4 and tuple(t.shape[-3:])==(16,32,72):
        x=t.reshape(-1,16,32,72)
        if x.shape[0]!=1: raise ValueError(f'Ambiguous batch in {tuple(t.shape)}')
        mel=F.pixel_shuffle(x,4)[0,0,:,:259]
        return mel.numpy()
    raise ValueError(f'Unsupported prediction tensor shape: {tuple(t.shape)}')

def load_file(p):
    p=Path(p).expanduser()
    if p.suffix=='.npy': return np.load(p,allow_pickle=True)
    return torch.load(p,map_location='cpu')

paths=[]
if PF_TEST_RESULTS.exists():
    df=pd.read_csv(PF_TEST_RESULTS)
    pred_cols=[c for c in df.columns if ('pred' in c.lower() or 'output' in c.lower()) and ('path' in c.lower() or 'file' in c.lower())]
    if pred_cols:
        for v in df[pred_cols[0]].tolist():
            p=Path(str(v)).expanduser()
            if not p.is_absolute(): p=PF_PREDICTION_DIR/p
            paths.append(p)

if not paths:
    candidates=[]
    for pat in ['*.npy','*.pt','*.pth']:
        candidates.extend(PF_PREDICTION_DIR.glob(pat))
    candidates=[p for p in candidates if p.name not in {'best.pt'}]
    if len(candidates)==159:
        paths=sorted(candidates)
    else:
        raise SystemExit(
            f'Could not uniquely map PF predictions. Found {len(candidates)} tensor files in '
            f'{PF_PREDICTION_DIR}. Add/verify a prediction-path column in {PF_TEST_RESULTS}.'
        )

if len(paths)!=159:
    raise SystemExit(f'Expected 159 PF predictions, got {len(paths)}')

for i,p in enumerate(paths):
    mel=to_norm_mel(load_file(p)).astype(np.float32)
    if mel.shape!=(128,259): raise ValueError((p,mel.shape))
    np.save(outdir/f'{i:04d}.npy',mel)
    if (i+1)%20==0 or i==158: print(f'exported {i+1}/159')

print('PF predictions standardized at:',outdir)
