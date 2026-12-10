"""Calibrate stage runtime, freeze schedules, generate paired pilot videos."""
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from allocation import choose

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'stage_allocation_pilot'


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if (HERE / 'results/started.json').exists():
        raise FileExistsError('Existing run: preserve it and use a new pilot folder')
    manifest = pd.read_csv(ROOT / 'tracking_pilot/results/sequence_manifest.csv')
    rows = manifest[manifest.role == 'train'].iloc[4:8]
    assert len(rows) == 4
    for p in rows.initial_image:
        assert Path(p).is_file(), p
    sources = list((HERE / 'code').glob('*.py')) + list((HERE / 'protocol').glob('*'))
    provenance = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sources}
    for p in [ROOT / 'pyramid_dit/pyramid_dit_for_video_gen_pipeline.py',
              ROOT / 'pyramid_dit/flux_modules/modeling_pyramid_flux.py',
              ROOT / 'pyramid_dit/flux_modules/modeling_flux_block.py']:
        provenance[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (HERE / 'results/started.json').write_text(json.dumps(dict(
        hashes=provenance, torch=torch.__version__, device=torch.cuda.get_device_name(),
        input_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in rows.initial_image}
    ), indent=2))
    from pyramid_dit import PyramidDiTForVideoGeneration
    model = PyramidDiTForVideoGeneration(str(ROOT / 'pyramid_flow_model'),
        model_name='pyramid_flux', model_dtype='bf16', model_variant='diffusion_transformer_384p')
    model.vae.enable_tiling()
    for module in [model.dit, model.vae, model.text_encoder]:
        module.to('cuda')
    stage = [0]
    events = []
    original = model.scheduler.set_timesteps
    def set_timesteps(steps, index, **kwargs):
        stage[0] = index
        return original(steps, index, **kwargs)
    model.scheduler.set_timesteps = set_timesteps
    def before(module, args):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append([stage[0], event, None])
    def after(module, args, output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events[-1][2] = event
    handles = [model.dit.register_forward_pre_hook(before), model.dit.register_forward_hook(after)]

    def generate(path, prompt, seed, steps):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        initial = Image.open(path).convert('RGB').resize((640, 384), Image.Resampling.LANCZOS)
        events.clear()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
            frames = model.generate_i2v(prompt=prompt, input_image=initial,
                num_inference_steps=steps, temp=16, video_guidance_scale=4.,
                output_type='pil', save_memory=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        totals = [sum(a.elapsed_time(b) / 1000 for s, a, b in events if s == i) for i in range(3)]
        counts = [sum(s == i for s, _, _ in events) for i in range(3)]
        assert len(frames) == 121 and all(counts)
        return frames, dict(seconds=seconds, stage_seconds=totals, stage_calls=counts,
                            peak_allocated_gb=torch.cuda.max_memory_allocated() / 2**30)

    calibration = manifest[manifest.sequence == 'bus'].iloc[0]
    timings = []
    for rep in range(3):  # first run is warmup, not used in calibration
        _, info = generate(calibration.initial_image, 'A bus drives forward, camera fixed.', 9000, [10]*3)
        timings.append(info)
    costs = np.median([x['stage_seconds'] for x in timings[1:]], axis=0) / 10
    schedules = dict(uniform=[10]*3, coarse=choose(costs, [2, 1, .5]), fine=choose(costs, [.5, 1, 2]))
    (HERE / 'results/calibration.json').write_text(json.dumps(dict(
        timings=timings, costs=costs.tolist(), schedules=schedules), indent=2))
    prompts = {
        'horsejump-low': 'A horse and rider jump over a fence, camera fixed.',
        'train': 'A train travels along the railway tracks, camera fixed.',
        'planes-water': 'An airplane moves across the water, camera fixed.',
        'schoolgirls': 'The girls walk forward together, camera fixed.'}
    tasks = [(row, seed, arm) for row in rows.itertuples(index=False)
             for seed in [2101, 2102] for arm in schedules]
    random.Random(20261118).shuffle(tasks)
    records = []
    for row, seed, arm in tasks:
        name = '{}_{}_{}'.format(row.sequence, seed, arm)
        frames, info = generate(row.initial_image, prompts[row.sequence], seed, schedules[arm])
        out = HERE / 'outputs' / name
        out.mkdir(exist_ok=False)
        for i, frame in enumerate(frames):
            frame.save(out / '{:04d}.png'.format(i))
        record = dict(name=name, sequence=row.sequence, seed=seed, arm=arm,
            steps=schedules[arm], prompt=prompts[row.sequence], frames=len(frames), **info)
        (out / 'metadata.json').write_text(json.dumps(record, indent=2))
        records.append(record)
        (HERE / 'results/generation.json').write_text(json.dumps(records, indent=2))
        print('COMPLETED {} {:.2f}s'.format(name, info['seconds']), flush=True)
    for handle in handles:
        handle.remove()

if __name__ == '__main__':
    main()
