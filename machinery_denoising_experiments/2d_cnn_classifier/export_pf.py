"""Export every existing test pair using the original three-stage PF evaluator path.

No mixtures are generated and PF is not retrained. Requires the PF GPU environment.
"""
import argparse
import copy
from pathlib import Path
import sys

from data import HERE, REPO, PAIR_MANIFEST, MEL_MANIFEST, load_records, manifest_signature, dump_json, write_csv


def pack_mel(mel):
    import torch.nn.functional as F
    if tuple(mel.shape) != (128, 259):
        raise ValueError(f'Unexpected Mel shape: {tuple(mel.shape)}')
    return F.pixel_unshuffle(F.pad(mel[None, None], (0, 29, 0, 0)), 4).unsqueeze(2)


def unpack_pf(packed):
    import torch.nn.functional as F
    return F.pixel_shuffle(packed.squeeze(2), 4)[:, 0, :128, :259]


def upsample_to(value, reference):
    import torch.nn.functional as F
    # This experiment has one temporal slice, as in the original evaluator.
    return F.interpolate(value.squeeze(2), size=reference.shape[-2:], mode='nearest').unsqueeze(2)


def denoise(model, schedulers, noisy_full, embeddings, steps):
    """Only the noisy observation and fixed text condition enter inference."""
    pyramid = model.get_pyramid_latent(noisy_full, 2)
    prompt, attention, pooled = embeddings

    def integrate(stage, start):
        scheduler = schedulers[stage]
        scheduler._step_index = None
        current = start.clone()
        for timestep in scheduler.timesteps[:steps]:
            outputs = model.dit(
                sample=[[current]],
                timestep_ratio=timestep.reshape(1).to(device=current.device, dtype=model.dtype),
                encoder_hidden_states=prompt, encoder_attention_mask=attention,
                pooled_projections=pooled,
            )
            if len(outputs) != 1:
                raise ValueError('Expected one velocity tensor for the active stage')
            current = scheduler.step(model_output=outputs[0], timestep=timestep, sample=current).prev_sample
        return current

    start = pyramid[0]
    for stage in range(3):
        endpoint = integrate(stage, start)
        if stage == 2:
            return unpack_pf(endpoint.float())[0].cpu()
        end_sigma = float(model.scheduler.end_sigmas[stage])
        clean_hat = (endpoint - end_sigma * pyramid[stage]) / (1 - end_sigma)
        next_sigma = float(model.scheduler.start_sigmas[stage + 1])
        start = next_sigma * pyramid[stage + 1] + (1 - next_sigma) * upsample_to(clean_hat, pyramid[stage + 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair-manifest', type=Path, default=PAIR_MANIFEST)
    parser.add_argument('--mel-manifest', type=Path, default=MEL_MANIFEST)
    parser.add_argument('--checkpoint', type=Path, default=REPO / 'audio_checkpoints_idmt_directmel_full/best.pt')
    parser.add_argument('--model-path', type=Path, default=REPO / 'pyramid_flow_model')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'pf_predictions')
    parser.add_argument('--steps', type=int, default=8, help='Euler steps per stage (original evaluation: 8)')
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    import torch
    from classifier import load_pair, checked_mel
    if not torch.cuda.is_available():
        raise RuntimeError('PF export requires CUDA in the existing PF environment; the classifier itself supports CPU.')
    records = load_records(args.pair_manifest, args.mel_manifest)
    test = [r for r in records if r['split'] == 'test']
    stat = args.checkpoint.stat()
    provenance = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_size=stat.st_size,
                      checkpoint_mtime_ns=stat.st_mtime_ns, model_path=str(args.model_path.resolve()),
                      manifest_sha256=manifest_signature(args.pair_manifest, args.mel_manifest),
                      steps_per_stage=args.steps, stages=[1, 2, 4], dtype='bf16',
                      test_pair_ids=[r['pair_id'] for r in test])
    import json
    meta = args.output_dir / 'export_config.json'
    if meta.exists():
        if json.loads(meta.read_text()) != provenance:
            raise ValueError('Export configuration changed; select a fresh --output-dir')
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Nonempty export directory has no provenance; select a fresh --output-dir')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dump_json(meta, provenance)
    sys.path.insert(0, str(REPO))
    from pyramid_dit import PyramidDiTForAudioGeneration
    model = PyramidDiTForAudioGeneration(
        model_path=str(args.model_path), model_dtype='bf16', model_name='pyramid_flux',
        use_gradient_checkpointing=False, load_text_encoder=True, use_video_encoder=False,
        use_temporal_causal=True, sample_ratios=[1, 1, 1], stages=[1, 2, 4],
    )
    # PyTorch 2.1 requires a string filename (not pathlib.Path) with mmap.
    ckpt = torch.load(str(args.checkpoint), map_location='cpu', weights_only=True, mmap=True)
    if ckpt.get('representation') != 'direct_normalized_logmel_pixel_unshuffle4':
        raise ValueError('Checkpoint is not the expected direct-Mel PF representation')
    model.dit.load_state_dict(ckpt['dit'])
    del ckpt
    model.dit.to('cuda').eval()
    if model.text_encoder is not None:
        model.text_encoder.to('cuda').eval()
    schedulers = []
    for stage in range(3):
        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(num_inference_steps=args.steps, stage_index=stage, device='cuda')
        schedulers.append(scheduler)
    results = []
    with torch.inference_mode():
        embeddings = model.get_text_embeddings(['machinery audio'], torch.zeros(1, device='cuda', dtype=torch.bool), torch.device('cuda'))
        for index, record in enumerate(test):
            obj = load_pair(record)
            clean, noisy = checked_mel(obj['clean']), checked_mel(obj['noisy'])
            path = args.output_dir / f'pair_{record["pair_id"]:06d}_prediction.pt'
            if path.exists():
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if int(saved['pair_id']) != record['pair_id'] or saved['state'] != record['state']:
                    raise ValueError(f'Cached prediction identity mismatch: {path}')
                if not torch.equal(saved['clean_mel'], clean) or not torch.equal(saved['noisy_mel'], noisy):
                    raise ValueError(f'Cached prediction references differ: {path}')
                prediction = checked_mel(saved['predicted_mel'])
            else:
                prediction = checked_mel(denoise(model, schedulers, pack_mel(noisy).to(device='cuda', dtype=model.dtype), embeddings, args.steps))
                saved = dict(pair_id=record['pair_id'], state=record['state'], noise_class=record['noise_class'],
                             snr_db=record['snr_db'], clean_mel=clean, noisy_mel=noisy, predicted_mel=prediction)
                temporary = path.with_suffix('.tmp')
                torch.save(saved, temporary)
                temporary.replace(path)
            results.append(dict(pair_id=record['pair_id'], baseline_mse=((noisy - clean) ** 2).mean().item(),
                                predicted_mse=((prediction - clean) ** 2).mean().item(), prediction_path=str(path.resolve())))
            print(f'Exported {index + 1}/{len(test)}: pair {record["pair_id"]}', flush=True)
    write_csv(args.output_dir / 'results.csv', results)


if __name__ == '__main__':
    main()
