"""Frozen flow inference on recorded IDMT noise; no clean targets or labels used."""
import argparse
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'single_scale_flow_comparison'))
from benchmark_resources import make_three, make_flowse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['pf', 'flowse'], required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    manifest_path = HERE / 'manifest.csv'
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    rows = pd.read_csv(manifest_path)
    checkpoint = (ROOT / 'audio_checkpoints_idmt_directmel_full/best.pt' if args.model == 'pf' else
                  HERE.parent / 'single_scale_flow_comparison/flowse/checkpoints/best.pt')
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    provenance = dict(model=args.model, manifest_sha256=manifest_hash, checkpoint=str(checkpoint),
                      checkpoint_sha256=checkpoint_hash, model_evaluations=24, n=len(rows))
    out = HERE / 'outputs' / args.model
    out.mkdir(parents=True, exist_ok=True)
    provenance_path = out / 'provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError('Cached predictions have different provenance')
    provenance_path.write_text(json.dumps(provenance, indent=2))
    infer = make_three() if args.model == 'pf' else make_flowse()
    with torch.inference_mode(), open(os.devnull, 'w') as sink:
        for i, row in enumerate(rows.itertuples()):
            output = out / f'{row.sample_id:05d}.npy'
            if output.exists():
                cached = np.load(output, allow_pickle=False)
                if cached.shape != (128, 259) or not np.isfinite(cached).all(): raise ValueError(f'Invalid cache: {output}')
                continue
            # Seed keyed by clip identity, independent of resumption or label.
            torch.manual_seed(60000 + row.sample_id)
            torch.cuda.manual_seed_all(60000 + row.sample_id)
            noisy = torch.from_numpy(np.load(row.input_path, allow_pickle=False)).unsqueeze(0).to('cuda')
            with contextlib.redirect_stdout(sink):
                result = infer(noisy).float().cpu().squeeze(0).numpy()
            if result.shape != (128, 259) or not np.isfinite(result).all(): raise ValueError('Invalid prediction')
            temporary = output.with_suffix('.tmp')
            with temporary.open('wb') as f: np.save(f, result)
            temporary.replace(output)
            if (i+1) % 100 == 0: print(f'{args.model}: {i+1}/{len(rows)}', flush=True)
    print(f'{args.model}: completed {len(rows)} clips', flush=True)


if __name__ == '__main__': main()
