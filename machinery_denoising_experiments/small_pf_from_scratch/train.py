"""Train either small PF schedule on the existing paired log-Mel tensors."""
import argparse
import contextlib
import csv
import os
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Subset
from model import ARCH, make_model
from experiment_common import MelPairs, pack, pack_mask

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['single', 'pyramid'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=7.5e-5)
    p.add_argument('--max-runtime-seconds', type=int, default=19000)
    p.add_argument('--max-train', type=int, default=0)
    p.add_argument('--max-val', type=int, default=0)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA GPU')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    accelerator = Accelerator(mixed_precision='bf16')
    train, val = MelPairs('train'), MelPairs('validation')
    if args.max_train: train = Subset(train, range(min(args.max_train, len(train))))
    if args.max_val: val = Subset(val, range(min(args.max_val, len(val))))
    if len(train) < 3 or len(val) < 3:
        raise ValueError('Each split needs at least three samples')
    train_loader = DataLoader(train, batch_size=3, shuffle=True, drop_last=True)
    val_loader = DataLoader(val, batch_size=3, shuffle=False, drop_last=False)
    model = make_model(args.variant, gradient_checkpointing=True)
    model.dit.to(accelerator.device)
    model.text_encoder.to(accelerator.device).eval()
    for param in model.text_encoder.parameters(): param.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.dit.parameters(), lr=args.lr, weight_decay=0.01)
    out = HERE / 'runs' / f'{args.variant}_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    history_path = out / 'history.csv'
    best, started = float('inf'), time.monotonic()
    print(f'{args.variant}: {sum(x.numel() for x in model.dit.parameters()):,} transformer parameters; '
          f'train={len(train)}, validation={len(val)}, seed={args.seed}', flush=True)

    def loss_for(batch):
        clean = batch['clean'].to(accelerator.device)
        noisy = batch['noisy'].to(accelerator.device)
        # The three-stage wrapper requires a multiple of three. Duplicate the
        # final validation item so every original validation row is included.
        if len(clean) < 3:
            n = 3 - len(clean)
            clean = torch.cat((clean, clean[-1:].expand(n, -1, -1)))
            noisy = torch.cat((noisy, noisy[-1:].expand(n, -1, -1)))
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), accelerator.autocast():
            loss, _ = model(packed_audio=pack(clean), noisy_packed_audio=pack(noisy),
                            packed_audio_mask=pack_mask(len(clean), accelerator.device),
                            text=['machinery audio'] * len(clean), accelerator=accelerator)
        return loss

    with history_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'validation_loss', 'seconds', 'partial_epoch'])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.dit.train()
            losses, partial = [], False
            for i, batch in enumerate(train_loader):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(batch)
                if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at epoch {epoch}, batch {i}')
                accelerator.backward(loss)
                torch.nn.utils.clip_grad_norm_(model.dit.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
                if (i + 1) % 40 == 0:
                    print(f'{args.variant} epoch {epoch}: {i+1}/{len(train_loader)}, loss={loss.item():.5f}', flush=True)
                if time.monotonic() - started >= args.max_runtime_seconds:
                    partial = i + 1 < len(train_loader)
                    break
            model.dit.eval()
            vals = []
            # Preserve training RNG; validation is reproducible across epochs.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
                torch.manual_seed(50000)
                torch.cuda.manual_seed_all(50000)
                for batch in val_loader:
                    vals.append(loss_for(batch).item())
            v = sum(vals) / len(vals)
            writer.writerow(dict(epoch=epoch, train_loss=sum(losses)/len(losses), validation_loss=v,
                                 seconds=time.monotonic()-started, partial_epoch=partial))
            f.flush()
            print(f'{args.variant} epoch {epoch}: validation loss={v:.6f}, partial={partial}', flush=True)
            if v < best:
                best = v
                torch.save(dict(dit={k: v.detach().cpu() for k,v in model.dit.state_dict().items()},
                                architecture=ARCH, variant=args.variant, seed=args.seed,
                                epoch=epoch, validation_loss=v, partial_epoch=partial,
                                train_count=len(train), validation_count=len(val),
                                denoiser_initialization='random', text_encoder='frozen pretrained PF'), out / 'best.pt')
            if partial or time.monotonic() - started >= args.max_runtime_seconds: break


if __name__ == '__main__': main()
