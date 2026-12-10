"""Frozen PF candidates from the predetermined first four train sequences."""
import json
import argparse
import time
from pathlib import Path
import pandas as pd
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'tracking_pilot'
PROMPTS=['The main object moves sideways naturally, camera fixed.',
         'The main object moves behind an obstacle and reappears, camera fixed.']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',default='short')
    parser.add_argument('--steps',type=int,default=4)
    parser.add_argument('--temp',type=int,default=4)
    args=parser.parse_args()
    if args.variant not in ('short','standard') or min(args.steps,args.temp)<1:
        raise ValueError('Invalid variant or generation budget')
    result_root=HERE/'results' if args.variant=='short' else HERE/'results'/args.variant
    output_root=HERE/'outputs/candidates' if args.variant=='short' else HERE/'outputs'/args.variant/'candidates'
    result_root.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    from pyramid_dit import PyramidDiTForVideoGeneration
    manifest=pd.read_csv(HERE/'results/sequence_manifest.csv')
    rows=manifest[manifest.role=='train'].head(4)
    if len(rows)!=4:raise ValueError('Expected four train seeds')
    model=PyramidDiTForVideoGeneration(str(ROOT/'pyramid_flow_model'),model_name='pyramid_flux',
        model_dtype='bf16',model_variant='diffusion_transformer_384p')
    model.vae.enable_tiling();model.dit.to('cuda');model.vae.to('cuda');model.text_encoder.to('cuda')
    output=[]
    for index,row in enumerate(rows.itertuples(index=False)):
        initial=Image.open(row.initial_image).convert('RGB').resize((640,384),Image.Resampling.LANCZOS)
        for j,prompt in enumerate(PROMPTS):
            seed=1000+index*2+j;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize();start=time.perf_counter()
            with torch.no_grad(),torch.cuda.amp.autocast(dtype=torch.bfloat16):
                frames=model.generate_i2v(prompt=prompt,input_image=initial,num_inference_steps=[args.steps]*3,
                    temp=args.temp,video_guidance_scale=4.0,output_type='pil',save_memory=True)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            name=f'{row.sequence}_p{j}';out=output_root/name;out.mkdir(parents=True,exist_ok=True)
            if list(out.glob('[0-9][0-9][0-9][0-9].png')):
                raise FileExistsError(f'Existing generated frames: {out}')
            initial.save(out/'input.png')
            for k,frame in enumerate(frames):frame.save(out/f'{k:04d}.png')
            info=dict(name=name,sequence=row.sequence,prompt=prompt,seed=seed,frames=len(frames),
                 initial_image=row.initial_image,x=row.x*640/row.width,y=row.y*384/row.height,
                 w=row.w*640/row.width,h=row.h*384/row.height,seconds=elapsed,steps=[args.steps]*3,temp=args.temp,
                 device=torch.cuda.get_device_name())
            (out/'metadata.json').write_text(json.dumps(info,indent=2)+'\n');output.append(info)
            print(f'{name}: {len(frames)} frames, {elapsed:.1f}s',flush=True)
    pd.DataFrame(output).to_csv(result_root/'candidates_manifest.csv',index=False)
if __name__=='__main__':main()
