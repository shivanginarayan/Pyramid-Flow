"""Train the authors' AEGAN-AD networks on normal IDMT clips; test fixed scores."""

import hashlib
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "AEGAN-AD/dcase22"
ASDKIT = HERE.parent / "annomaly_detection_dcase_asd_toolkit"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(ASDKIT))
from net import Discriminator, Generator  # noqa: E402
from run_broken_only_idmt import load_data  # noqa: E402
from run_thresholded_idmt import load_validation  # noqa: E402

OUTPUT = HERE / "results/idmt_broken_only"
CHECKPOINT = HERE / "aegan_final.pt"
SEED = 42
EPOCHS = 60
BATCH = 64  # IDMT adaptation: smaller than the paper's 512 to fit cluster memory.
PATCH_STRIDE = 16  # IDMT adaptation: paper used stride 1 on longer DCASE clips.
QUANTILE = 0.95
CONFIG = {
    "mt": "engine",  # DCASE model has no electric-engine category; enables first norm.
    "net": {"act": ["leakyrelu", "relu"], "normalize": {"d": "ln", "g": "ln"},
            "nz": 256, "ndf": 32, "ngf": 32, "isize": 128},
}


def mel_db(path):
    wave, rate = sf.read(path, dtype="float32")
    if rate != 44100 or wave.ndim != 1 or len(wave) != 132300:
        raise ValueError(f"Unexpected 3-second mono 44.1-kHz waveform: {path}")
    mel = librosa.feature.melspectrogram(y=wave, sr=rate, n_fft=2048,
                                         hop_length=512, n_mels=128)
    result = librosa.power_to_db(mel, ref=1).astype(np.float32)
    if result.shape[0] != 128 or result.shape[1] < 128 or not np.isfinite(result).all():
        raise ValueError(f"Invalid spectrogram: {path}")
    return result


def patches(spec):
    starts = list(range(0, spec.shape[1] - 127, PATCH_STRIDE))
    if starts[-1] != spec.shape[1] - 128:
        starts.append(spec.shape[1] - 128)
    array = np.stack([spec[:, i:i + 128] for i in starts]).astype(np.float32)
    return torch.from_numpy(array[:, None])


def weights_init(module):
    name = module.__class__.__name__
    if "Conv" in name:
        module.weight.data.normal_(0, 0.02)
    elif "BatchNorm" in name:
        module.weight.data.normal_(1, 0.02)


def prepare_train(data):
    train = data[data.role == "reference"].drop_duplicates("clean_source_path")
    if len(train) != 161:
        raise ValueError("Expected 161 distinct normal training source clips")
    mels = [mel_db(path) for path in train.clean_output_path]
    maximum = float(max(x.max() for x in mels))
    minimum = float(min(x.min() for x in mels))
    if maximum <= minimum:
        raise ValueError("Constant training spectrograms")
    center, scale = (maximum + minimum) / 2, (maximum - minimum) / 2
    samples = torch.cat([patches((x - center) / scale) for x in mels])
    print(f"Train: {len(train)} clean normal sources, {len(samples)} patches; scale=({minimum:.3f},{maximum:.3f})", flush=True)
    return samples, center, scale


def train(data, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    samples, center, scale = prepare_train(data)
    net_d = Discriminator(CONFIG).to(device)
    net_g = Generator(CONFIG).to(device)
    net_d.apply(weights_init)
    net_g.apply(weights_init)
    opt_d = torch.optim.Adam(net_d.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(net_g.parameters(), lr=0.0002, betas=(0.5, 0.999))
    for epoch in range(EPOCHS):
        net_d.train(); net_g.train()
        order = torch.randperm(len(samples))
        d_total = g_total = 0.0
        batches = 0
        for indices in order.split(BATCH):
            if len(indices) < 2:
                continue
            x = samples[indices].to(device)
            # Authors' WGAN-GP discriminator loss, lambda_gp=10.
            fake = net_g(x).detach()
            d_real = net_d(x)[0].mean()
            d_fake = net_d(fake)[0].mean()
            alpha = torch.rand(len(x), 1, 1, 1, device=device)
            interp = (alpha * x + (1 - alpha) * fake).requires_grad_(True)
            interp_score = net_d(interp)[0]
            grad = torch.autograd.grad(interp_score, interp,
                                       grad_outputs=torch.ones_like(interp_score),
                                       create_graph=True)[0]
            gp = ((grad.flatten(1).norm(2, dim=1) - 1) ** 2).mean()
            d_loss = -d_real + d_fake + 10 * gp
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            # Authors' generator reconstruction + discriminator feature match.
            fake = net_g(x)
            with torch.no_grad():
                real_features = net_d(x)[1].mean(dim=0)
            fake_features = net_d(fake)[1].mean(dim=0)
            g_loss = F.mse_loss(fake, x) + 0.1 * F.mse_loss(fake_features, real_features)
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            d_total += float(d_loss.detach()); g_total += float(g_loss.detach())
            batches += 1
        print(f"epoch {epoch+1}/{EPOCHS}: D={d_total/batches:.5f}, G={g_total/batches:.5f}", flush=True)
    torch.save({"netD": net_d.state_dict(), "netG": net_g.state_dict(),
                "center": center, "scale": scale, "epoch": EPOCHS,
                "config": CONFIG}, CHECKPOINT)
    print(f"Saved fixed final-epoch checkpoint: {CHECKPOINT}", flush=True)
    return net_d, net_g, center, scale


def score_clip(path, net_d, net_g, center, scale, device):
    x = patches((mel_db(path) - center) / scale).to(device)
    net_d.eval(); net_g.eval()
    with torch.inference_mode():
        recon = net_g(x)
        _, feats = net_d(x)
        # Paper's G_x_2_sum is sum over patches of pixelwise squared error.
        # Here patch stride is fixed, so it is directly comparable per clip.
        recon_score = float((recon - x).square().sum().cpu())
        feature = feats.mean(dim=0).cpu().numpy()
    return recon_score, feature


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("AEGAN-AD training requires a GPU; submit run_gpu.slurm")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    original, _ = load_data()
    data = load_validation(original)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if CHECKPOINT.exists():
        saved = torch.load(CHECKPOINT, map_location="cpu")
        if saved["epoch"] != EPOCHS or saved["config"] != CONFIG:
            raise ValueError("Existing AEGAN checkpoint has different settings")
        net_d = Discriminator(CONFIG).to(device); net_g = Generator(CONFIG).to(device)
        net_d.load_state_dict(saved["netD"]); net_g.load_state_dict(saved["netG"])
        center, scale = saved["center"], saved["scale"]
        print(f"Reused checkpoint: {CHECKPOINT}", flush=True)
    else:
        net_d, net_g, center, scale = train(data, device)
    reference = data[data.role == "reference"].drop_duplicates("clean_source_path")
    reference_features = [score_clip(path, net_d, net_g, center, scale, device)[1]
                          for path in reference.clean_output_path]
    knn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(np.stack(reference_features))
    rows, summaries = [], []
    evaluation = data[data.role != "reference"]
    for modality, column in (("clean", "clean_output_path"),
                             ("noisy", "noisy_output_path"), ("pf", "output_wav")):
        scores = []
        for i, row in enumerate(evaluation.itertuples(), 1):
            recon, feat = score_clip(getattr(row, column), net_d, net_g, center, scale, device)
            d_knn = float(knn.kneighbors(feat[None, :])[0].sum())
            scores.append((recon, d_knn))
            if i % 40 == 0 or i == len(evaluation):
                print(f"{modality}: scored {i}/{len(evaluation)}", flush=True)
        for j, method in enumerate(("G_x_2_sum", "D_knn")):
            part = evaluation[["pair_id", "clean_source_path", "state", "role"]].copy()
            part["modality"] = modality
            part["method"] = method
            part["anomaly_score"] = np.asarray(scores)[:, j]
            cutoff = float(np.quantile(part.loc[part.role == "calibration", "anomaly_score"],
                                       QUANTILE, method="higher"))
            test = part[part.role == "evaluation"].copy()
            test["threshold"] = cutoff
            test["actual_broken"] = test.state == "broken"
            test["predicted_broken"] = test.anomaly_score > cutoff
            truth, pred = test.actual_broken.to_numpy(), test.predicted_broken.to_numpy()
            tp, tn = int((truth & pred).sum()), int((~truth & ~pred).sum())
            fp, fn = int((~truth & pred).sum()), int((truth & ~pred).sum())
            summaries.append(dict(method=method, modality=modality, auroc=float(roc_auc_score(truth, test.anomaly_score)),
                                  accuracy=(tp + tn) / len(test), broken_recall=tp / 57,
                                  normal_specificity=tn / 102, false_alarms=fp, missed_broken=fn,
                                  threshold=cutoff))
            rows.append(test)
    pd.DataFrame(summaries).to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(OUTPUT / "per_pair_predictions.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps({
        "method": "Authors' AEGAN-AD generator and discriminator, IDMT training adapter",
        "official_code": "https://github.com/jianganbai/AEGAN-AD",
        "official_commit": "8b10b1b39b301fc0b44270e1f0b9ab354440e5f5",
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "train": "161 distinct clean normal IDMT training sources (good + heavy load), 60 epochs; no anomalies used",
        "features": "Authors' 2048 FFT/512 hop/128 Mel, librosa power_to_db and train-global min-max scaling",
        "adaptations": ["3-second 44.1-kHz IDMT clips instead of DCASE", "stride-16 overlapping patches instead of stride 1",
                        "batch 64 instead of 512", "final-epoch checkpoint, no test-label model/metric selection",
                        "engine uses first encoder normalization because no matching DCASE machine category exists"],
        "scores": "Both G_x_2_sum reconstruction and D_knn discriminator scores fixed before test; same clean-trained model evaluates all three inputs",
        "calibration": "101 normal validation mixtures, separate 95th-percentile cutoff per score/input",
        "test": "159 mixtures (102 normal, 57 broken)",
    }, indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
