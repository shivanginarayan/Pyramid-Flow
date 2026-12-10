"""Same resident inputs and timing boundaries for the three denoisers."""
import argparse
import contextlib
import json
import os
import numpy as np
import pandas as pd
import torch
from shared import HERE, make_infer


def main():
    p=argparse.ArgumentParser(); p.add_argument('--kind',choices=['pf','flowse','cnn'],required=True); args=p.parse_args()
    torch.set_num_threads(4)
    manifest=pd.read_csv(HERE/'existing_manifest.csv')
    rows=manifest.loc[manifest.split=='test'].iloc[:33]
    inputs=[torch.load(r.tensor_path,map_location='cpu',weights_only=True)['noisy'].float()[None].cuda() for r in rows.itertuples()]
    infer=make_infer(args.kind)
    times=[]
    with torch.inference_mode(),open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
        for x in inputs[:3]: infer(x)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for x in inputs[3:]:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record(); infer(x); b.record(); b.synchronize(); times.append(a.elapsed_time(b))
    data=dict(method=args.kind,device=torch.cuda.get_device_name(),clips=len(times),warmups=3,
              mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),
              peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
              note='Original precisions retained; PF memory includes frozen text encoder. Same ordered 30 clips. Loading, transfers and I/O excluded.')
    out=HERE/'results'; out.mkdir(exist_ok=True)
    (out/f'benchmark_{args.kind}.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data),flush=True)


if __name__=='__main__': main()
