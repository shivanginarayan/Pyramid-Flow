"""Generate short image-conditioned PF videos from fixed, recorded inputs."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2]
PILOT=ROOT/'tracking_pilot'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default=str(ROOT/'assets/the_great_wall.jpg'))
    parser.add_argument('--prompt',default='A smooth cinematic camera moves slowly along the Great Wall.')
    parser.add_argument('--name',default='smoke')
    parser.add_argument('--seed',type=int,default=123)
    parser.add_argument('--temp',type=int,default=4)
    parser.add_argument('--steps',type=int,default=4)
    args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    from pyramid_dit import PyramidDiTForVideoGeneration
    torch.cuda.set_device(0);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    image=Image.open(args.input).convert('RGB').resize((640,384),Image.Resampling.LANCZOS)
    model=PyramidDiTForVideoGeneration(str(ROOT/'pyramid_flow_model'),model_name='pyramid_flux',
        model_dtype='bf16',model_variant='diffusion_transformer_384p')
    model.vae.enable_tiling();model.dit.to('cuda');model.vae.to('cuda');model.text_encoder.to('cuda')
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.no_grad(),torch.cuda.amp.autocast(dtype=torch.bfloat16):
        frames=model.generate_i2v(prompt=args.prompt,input_image=image,num_inference_steps=[args.steps]*3,
            temp=args.temp,video_guidance_scale=4.0,output_type='pil',save_memory=True)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    out=PILOT/'outputs'/args.name;out.mkdir(parents=True,exist_ok=True)
    for i,frame in enumerate(frames):frame.save(out/f'{i:04d}.png')
    image.save(out/'input.png')
    (out/'metadata.json').write_text(json.dumps(dict(input=args.input,prompt=args.prompt,seed=args.seed,
        steps_per_stage=args.steps,temp=args.temp,frames=len(frames),seconds=elapsed,
        peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,device=torch.cuda.get_device_name()),indent=2)+'\n')
    print(f'Generated {len(frames)} frames in {elapsed:.1f}s; saved {out}',flush=True)

if __name__=='__main__':main()
