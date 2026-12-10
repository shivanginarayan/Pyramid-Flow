"""Export existing normal-state train/validation pairs through frozen PF.

No model training or new noise mixing. CUDA is needed except for --check.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


HERE = Path(__file__).resolve().parent
MACHINERY = HERE.parent
PROJECT = MACHINERY.parent
CLASSIFIER = MACHINERY / "2d_cnn_classifier"
sys.path.insert(0, str(CLASSIFIER))
sys.path.insert(0, str(MACHINERY / "imcra-issa"))
sys.path.insert(0, str(MACHINERY))

from data import (MEL_MANIFEST, PAIR_MANIFEST, REPO, dump_json, load_records,
                  manifest_signature, write_csv)
from export_pf import denoise, pack_mel
from pf_waveform_snr import Reconstruction
from common import load_audio


DEFAULT_OUTPUT = HERE / "pf_train_normals"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--state", choices=("good", "heavyload", "both"), default="good")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=REPO / "audio_checkpoints_idmt_directmel_full/best.pt")
    parser.add_argument("--model-path", type=Path, default=REPO / "pyramid_flow_model")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    defaults = {("train", "good"): DEFAULT_OUTPUT,
                ("train", "heavyload"): HERE / "pf_train_heavyload",
                ("val", "both"): HERE / "pf_validation_normals"}
    if (args.split, args.state) not in defaults:
        parser.error("Supported selections: train/good, train/heavyload, val/both")
    args.output_dir = args.output_dir or defaults[(args.split, args.state)]
    if args.steps <= 0:
        parser.error("--steps must be positive")
    records = load_records(PAIR_MANIFEST, MEL_MANIFEST)
    states = {"good", "heavyload"} if args.state == "both" else {args.state}
    normals = [r for r in records if r["split"] == args.split and r["state"] in states]
    sources = {r["clean_source_path"] for r in normals}
    expected = {("train", "good"): (219, 73),
                ("train", "heavyload"): (234, 88),
                ("val", "both"): (101, 35)}[(args.split, args.state)]
    if (len(normals), len(sources)) != expected:
        raise ValueError(f"Expected {expected} {args.state} training mixtures/sources")
    if args.check:
        print(f"Ready: {len(normals)} existing {args.split}/{args.state} mixtures, {len(sources)} source clips")
        return

    import torch
    from classifier import checked_mel, load_pair
    if not torch.cuda.is_available():
        raise RuntimeError("PF export requires a scheduled CUDA GPU")
    torch.set_num_threads(2)
    provenance = dict(
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_size=args.checkpoint.stat().st_size,
        checkpoint_mtime_ns=args.checkpoint.stat().st_mtime_ns,
        model_path=str(args.model_path.resolve()),
        manifest_sha256=manifest_signature(PAIR_MANIFEST, MEL_MANIFEST),
        steps_per_stage=args.steps, stages=[1, 2, 4], dtype="bf16",
        selection=f"all existing {args.split}/{args.state} pairs only",
        pair_ids=[r["pair_id"] for r in normals],
    )
    meta = args.output_dir / "export_config.json"
    if meta.exists() and json.loads(meta.read_text()) != provenance:
        raise ValueError("Existing export configuration differs; choose a new output directory")
    if not meta.exists() and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Nonempty export directory has no provenance")
    (args.output_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "wav").mkdir(exist_ok=True)
    if not meta.exists():
        dump_json(meta, provenance)

    sys.path.insert(0, str(PROJECT))
    from pyramid_dit import PyramidDiTForAudioGeneration
    model = PyramidDiTForAudioGeneration(
        model_path=str(args.model_path), model_dtype="bf16", model_name="pyramid_flux",
        use_gradient_checkpointing=False, load_text_encoder=True,
        use_video_encoder=False, use_temporal_causal=True,
        sample_ratios=[1, 1, 1], stages=[1, 2, 4],
    )
    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=True, mmap=True)
    if ckpt.get("representation") != "direct_normalized_logmel_pixel_unshuffle4":
        raise ValueError("Unexpected PF representation")
    model.dit.load_state_dict(ckpt["dit"])
    del ckpt
    model.dit.to("cuda").eval()
    if model.text_encoder is not None:
        model.text_encoder.to("cuda").eval()
    schedulers = []
    for stage in range(3):
        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(num_inference_steps=args.steps, stage_index=stage, device="cuda")
        schedulers.append(scheduler)
    decoder = Reconstruction()
    rows = []
    with torch.inference_mode():
        embeddings = model.get_text_embeddings(
            ["machinery audio"], torch.zeros(1, device="cuda", dtype=torch.bool), torch.device("cuda")
        )
        for index, record in enumerate(normals, 1):
            pair_id = record["pair_id"]
            obj = load_pair(record)
            noisy_mel = checked_mel(obj["noisy"])
            prediction_path = args.output_dir / "predictions" / f"pair_{pair_id:06d}.pt"
            if prediction_path.exists():
                saved = torch.load(prediction_path, map_location="cpu", weights_only=True)
                if int(saved["pair_id"]) != pair_id or not torch.equal(saved["noisy_mel"], noisy_mel):
                    raise ValueError(f"Cached prediction identity mismatch: {prediction_path}")
                prediction = checked_mel(saved["predicted_mel"])
            else:
                prediction = checked_mel(denoise(
                    model, schedulers, pack_mel(noisy_mel).to(device="cuda", dtype=model.dtype),
                    embeddings, args.steps,
                ))
                temporary = prediction_path.with_suffix(".tmp")
                torch.save(dict(pair_id=pair_id, noisy_mel=noisy_mel,
                                predicted_mel=prediction), temporary)
                temporary.replace(prediction_path)
            output_wav = args.output_dir / "wav" / f"pair_{pair_id:06d}.wav"
            if not output_wav.exists():
                noisy = load_audio(record["noisy_path"])
                reconstructed = decoder.decode(prediction.numpy(), decoder.phase(noisy), len(noisy))
                if len(reconstructed) != len(noisy) or not np.isfinite(reconstructed).all():
                    raise ValueError(f"Invalid PF waveform: pair {pair_id}")
                sf.write(output_wav, reconstructed, 44100, subtype="FLOAT")
            rows.append(dict(pair_id=pair_id, split=args.split, state=record["state"],
                             clean_source_path=record["clean_source_path"],
                             noise_class=record["noise_class"], snr_db=record["snr_db"],
                             noisy_wav=record["noisy_path"], clean_wav=record["clean_path"],
                             prediction_path=str(prediction_path.resolve()),
                             output_wav=str(output_wav.resolve())))
            print(f"Exported {index}/{len(normals)}: pair {pair_id}", flush=True)
    write_csv(args.output_dir / "manifest.csv", rows)
    print(f"Saved {len(rows)} PF-denoised normal references at {args.output_dir}")


if __name__ == "__main__":
    main()
