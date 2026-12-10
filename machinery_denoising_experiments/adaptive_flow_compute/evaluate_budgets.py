"""Evaluate fixed inference budgets using existing IDMT flow checkpoints.

This is deliberately a separate evaluation: no model is retrained and no
test target is used to choose an inference budget.
"""

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent / "single_scale_flow_comparison"
sys.path.insert(0, str(COMPARISON))
from experiment_common import MelPairs, pack, unpack  # noqa: E402


def load_local(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(name, device):
    if name == "single_scale_pf":
        source = COMPARISON / "single_scale_pf"
        training = load_local("adaptive_pf_train", source / "train.py")
        model = training.make_model(gradient_checkpointing=False)
        checkpoint = torch.load(source / "checkpoints/best.pt", map_location="cpu")
        if checkpoint.get("stages") != [1]:
            raise ValueError("Expected the trained single-scale PF checkpoint")
        model.dit.load_state_dict(checkpoint["dit"], strict=True)
        model.dit.to(device).eval()
        model.text_encoder.to(device).eval()
        with torch.no_grad():
            prompt = model.get_text_embeddings(
                ["machinery audio"], torch.zeros(1, dtype=torch.bool, device=device), device
            )
        return model, prompt
    source = COMPARISON / "flowse"
    wrapper = load_local("adaptive_flowse_wrapper", source / "flowse_idmt.py")
    checkpoint = torch.load(source / "checkpoints/best.pt", map_location="cpu")
    config = checkpoint["architecture"]
    model = wrapper.build_model(config["dim"], config["depth"], config["heads"],
                                checkpoint_activations=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), wrapper


@torch.inference_mode()
def predict(name, model, auxiliary, noisy, pair_id, steps, device):
    if name == "flowse":
        # The same starting Gaussian is used for every budget for this clip.
        torch.manual_seed(60000 + pair_id)
        torch.cuda.manual_seed_all(60000 + pair_id)
        mel = noisy.transpose(1, 2).contiguous()
        text = auxiliary.no_transcript(1, device)
        output, _ = model.sample(cond=mel, text=text, steps=steps,
                                 cfg_strength=0.0, drop_text=False)
        return output[0].float().transpose(0, 1).contiguous()

    import copy
    scheduler = copy.deepcopy(model.scheduler)
    scheduler.set_timesteps(steps, stage_index=0, device=device)
    current = pack(noisy).to(dtype=model.dtype)
    prompt, attention_mask, pooled = auxiliary
    for timestep in scheduler.timesteps:
        velocity = model.dit(
            sample=[[current]],
            timestep_ratio=timestep.reshape(1).to(dtype=model.dtype),
            encoder_hidden_states=prompt,
            encoder_attention_mask=attention_mask,
            pooled_projections=pooled,
        )[0]
        current = scheduler.step(velocity, timestep, current).prev_sample
    return unpack(current)[0].float()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="") as handle:
            previous = list(csv.DictReader(handle))
        combined = {(int(row["pair_id"]), int(row["steps"])): row for row in previous}
        combined.update({(int(row["pair_id"]), int(row["steps"])): row for row in rows})
        rows = [combined[key] for key in sorted(combined)]
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("single_scale_pf", "flowse"), required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 8, 12, 24])
    parser.add_argument("--max-samples", type=int, default=0, help="Smoke check only")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run this evaluation on a CUDA GPU")
    if sorted(set(args.budgets)) != args.budgets or min(args.budgets) < 1:
        raise ValueError("Budgets must be unique, positive, and sorted")
    device = torch.device("cuda")
    data = MelPairs(args.split)
    if args.max_samples:
        data = torch.utils.data.Subset(data, range(min(len(data), args.max_samples)))
    model, auxiliary = load_model(args.model, device)
    output_dir = HERE / "results" / args.model / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, batch in enumerate(DataLoader(data, batch_size=1, shuffle=False)):
        pair_id = int(batch["pair_id"].item())
        noisy = batch["noisy"].to(device)
        clean = batch["clean"].to(device)
        noisy_mse = float(((noisy - clean) ** 2).mean().item())
        for steps in args.budgets:
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = predict(args.model, model, auxiliary, noisy, pair_id, steps, device)
            torch.cuda.synchronize()
            elapsed_ms = 1000 * (time.perf_counter() - start)
            if output.shape != clean[0].shape or not torch.isfinite(output).all():
                raise ValueError(f"Invalid output for {pair_id}, steps={steps}")
            mse = float(((output - clean[0]) ** 2).mean().item())
            target_dir = output_dir / f"steps_{steps}"
            target_dir.mkdir(exist_ok=True)
            np.save(target_dir / f"{pair_id:04d}.npy", output.cpu().numpy())
            rows.append(dict(pair_id=pair_id, state=batch["state"][0],
                             noise_class=batch["noise_class"][0],
                             snr_db=float(batch["snr_db"].item()),
                             steps=steps, noisy_mse=noisy_mse,
                             denoised_mse=mse, inference_ms=elapsed_ms))
        if (index + 1) % 20 == 0 or index + 1 == len(data):
            print(f"{args.model} {args.split}: {index + 1}/{len(data)}", flush=True)
    write_csv(output_dir / "budget_results.csv", rows)
    print(f"Saved {output_dir / 'budget_results.csv'}", flush=True)


if __name__ == "__main__":
    main()
