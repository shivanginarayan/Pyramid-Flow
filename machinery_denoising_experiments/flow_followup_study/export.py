"""Cache denoised pairs and reconstruction metrics without label-conditioned inference."""
import argparse
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from shared import HERE, CHECKPOINTS, make_infer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=list(CHECKPOINTS), required=True)
    p.add_argument('--dataset', choices=['existing','severity'], default='existing')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--tag')
    p.add_argument('--split', default='all', choices=['all','test'])
    args = p.parse_args()
    torch.set_num_threads(4)
    path = args.checkpoint or CHECKPOINTS[args.kind]
    manifest = HERE / f'{args.dataset}_manifest.csv'
    frame = pd.read_csv(manifest)
    if args.split == 'test': frame = frame.loc[frame.split == 'test']
    out = HERE / 'outputs' / args.dataset / (args.tag or args.kind)
    out.mkdir(parents=True, exist_ok=True)
    provenance = dict(checkpoint=str(path.resolve()), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), kind=args.kind, split=args.split,
        inference_steps=1 if args.kind=='cnn' else 24, seed_rule='60000 + sample_id')
    meta = out / 'provenance.json'
    if meta.exists() and json.loads(meta.read_text()) != provenance: raise ValueError('Cache provenance mismatch')
    meta.write_text(json.dumps(provenance, indent=2))
    infer = make_infer(args.kind, path)
    rows, times = [], []
    with torch.inference_mode(), open(os.devnull,'w') as sink:
        for index, row in enumerate(frame.itertuples()):
            pair = torch.load(row.tensor_path, map_location='cpu', weights_only=True)
            noisy, clean = pair['noisy'].float(), pair['clean'].float()
            dest = out / f'{row.sample_id:05d}.npy'
            if dest.exists():
                result = np.load(dest, allow_pickle=False)
            else:
                torch.manual_seed(60000+row.sample_id)
                torch.cuda.manual_seed_all(60000+row.sample_id)
                x = noisy[None].cuda()
                torch.cuda.synchronize()
                start = time.perf_counter()
                with contextlib.redirect_stdout(sink): pred = infer(x)
                torch.cuda.synchronize()
                times.append(time.perf_counter()-start)
                result = pred.float().cpu().squeeze(0).numpy()
                np.save(dest, result)
            if result.shape != (128,259) or not np.isfinite(result).all(): raise ValueError('Invalid prediction')
            rows.append(dict(sample_id=row.sample_id, split=row.split, state=row.state, snr_db=row.snr_db,
                             noisy_mse=float((noisy-clean).square().mean()),
                             output_mse=float((torch.from_numpy(result)-clean).square().mean())))
            if (index+1)%100==0: print(f'{args.kind} {args.dataset}: {index+1}/{len(frame)}', flush=True)
    pd.DataFrame(rows).to_csv(out/'reconstruction.csv', index=False)
    (out/'timing.json').write_text(json.dumps(dict(n_timed=len(times), mean_seconds=float(np.mean(times)) if times else None,
        note='Incidental inference times; first call included, no model loading or file I/O; not a controlled benchmark.'),indent=2))
    if args.dataset=='existing' and args.split=='all':
        # Equal ordered held-out clips, resident GPU inputs, three warm-ups.
        test=frame.loc[frame.split=='test'].iloc[:33]
        inputs=[torch.load(r.tensor_path,map_location='cpu',weights_only=True)['noisy'].float()[None].cuda()
                for r in test.itertuples()]
        elapsed=[]
        with torch.inference_mode(),open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            for x in inputs[:3]: infer(x)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            for x in inputs[3:]:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record(); infer(x); end.record(); end.synchronize()
                elapsed.append(start.elapsed_time(end))
        (out/'resources.json').write_text(json.dumps(dict(kind=args.kind,device=torch.cuda.get_device_name(),
            warmups=3,clips=len(elapsed),mean_ms=float(np.mean(elapsed)),
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            measurement='CUDA events, resident inputs to output, same ordered 30 clips; model loading and I/O excluded',
            note='Original model precisions retained. PF memory includes its frozen text encoder; CNN uses one forward pass.'),indent=2))
    print(f'Completed {args.kind}: {args.dataset}, {len(frame)} pairs', flush=True)


if __name__ == '__main__': main()
