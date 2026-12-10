"""Score PF reconstruction and our IMCRA-ISSA reproduction on identical Data A test pairs.

PF is a direct log-Mel model. Its waveform here is reconstructed by inverse Mel
power plus the noisy observation's STFT phase, as in pf_waveform_snr.py.
The clean waveform is used for scoring only; IMCRA-ISSA receives noisy audio.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

from imcra_issa import Settings, denoise


HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset_a_pf_44k"
RUN = HERE / "runs" / "pf_data_a_44k_seed42"
PREDICTIONS = RUN / "test_eval"
OUTPUT = RUN / "data_a_snr_comparison"
SAMPLE_RATE = 44100
N_FFT = 2048
HOP = 512
N_MELS = 128
EPS = 1e-6
FRAME_LENGTH = 1024  # Assumption: paper does not specify segment length.


def read_audio(path):
    waveform, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE or waveform.ndim != 1 or len(waveform) != SAMPLE_RATE * 3:
        raise ValueError(f"Unexpected waveform rate/shape: {path}")
    if not np.isfinite(waveform).all():
        raise ValueError(f"Non-finite waveform: {path}")
    return waveform


def waveform_snr(clean, estimate):
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if clean.shape != estimate.shape:
        raise ValueError("Waveform lengths differ")
    return float(10 * np.log10((np.mean(clean ** 2) + 1e-12) /
                               (np.mean((estimate - clean) ** 2) + 1e-12)))


def segmental_snr(clean, estimate):
    count = len(clean) // FRAME_LENGTH
    clean = clean[:count * FRAME_LENGTH].astype(np.float64).reshape(count, FRAME_LENGTH)
    estimate = estimate[:count * FRAME_LENGTH].astype(np.float64).reshape(count, FRAME_LENGTH)
    clean_energy = np.sum(clean ** 2, axis=1)
    error_energy = np.sum((estimate - clean) ** 2, axis=1)
    return float(np.mean(10 * np.log10((clean_energy + 1e-12) /
                                     (error_energy + 1e-12))))


class MelCodec:
    def __init__(self, mean, std):
        self.mean = float(mean)
        self.std = float(std)
        self.window = torch.hann_window(N_FFT)
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
            n_mels=N_MELS, power=2.0,
        )
        self.inverse = torchaudio.transforms.InverseMelScale(
            n_stft=N_FFT // 2 + 1, n_mels=N_MELS,
            sample_rate=SAMPLE_RATE, f_min=0.0, f_max=SAMPLE_RATE / 2,
            norm=None, mel_scale="htk", driver="gels",
        )

    def encode(self, waveform):
        mel = self.mel(torch.from_numpy(waveform))
        return (torch.log(mel + EPS) - self.mean) / self.std

    def phase(self, waveform):
        spectrum = torch.stft(
            torch.from_numpy(waveform), n_fft=N_FFT, hop_length=HOP,
            win_length=N_FFT, window=self.window, center=True,
            pad_mode="reflect", normalized=False, onesided=True,
            return_complex=True,
        )
        return torch.polar(torch.ones_like(spectrum.real), torch.angle(spectrum))

    def decode(self, normalized_mel, phase, length):
        mel = torch.as_tensor(normalized_mel, dtype=torch.float32)
        if tuple(mel.shape) != (N_MELS, phase.shape[-1]):
            raise ValueError("Mel and phase frame counts differ")
        power = torch.clamp(torch.exp(mel * self.std + self.mean) - EPS, min=0)
        if not torch.isfinite(power).all():
            raise ValueError("Non-finite predicted Mel power")
        spectrum_power = self.inverse(power)
        estimate = torch.istft(
            torch.sqrt(spectrum_power) * phase, n_fft=N_FFT,
            hop_length=HOP, win_length=N_FFT, window=self.window,
            center=True, normalized=False, onesided=True, length=length,
        ).numpy()
        if not np.isfinite(estimate).all():
            raise ValueError("Non-finite reconstructed waveform")
        return estimate


def main():
    torch.set_num_threads(1)
    manifest = pd.read_csv(DATA / "mel_pairs_manifest.csv")
    test = manifest[manifest.split == "test"].sort_values("pair_id")
    train_val = manifest[manifest.split != "test"]
    if len(test) != 90 or test.pair_id.nunique() != 90:
        raise ValueError("Expected 90 unique test pairs")
    if set(test.clip_id) & set(train_val.clip_id):
        raise ValueError("Test clip overlaps training or validation")
    reported = pd.read_csv(PREDICTIONS / "test_results.csv").set_index("pair_id")
    if set(test.pair_id) != set(reported.index):
        raise ValueError("PF test results and manifest identities differ")
    stats = json.loads((DATA / "mel_normalization_stats.json").read_text())
    codec = MelCodec(stats["global_mean"], stats["global_std"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "pf_wav").mkdir(exist_ok=True)
    (OUTPUT / "imcra_wav").mkdir(exist_ok=True)
    rows = []
    with torch.inference_mode():
        for index, row in enumerate(test.itertuples(), 1):
            pair_id = int(row.pair_id)
            prediction_path = PREDICTIONS / f"pair_{pair_id:06d}_prediction.pt"
            saved = torch.load(prediction_path, map_location="cpu", weights_only=True)
            if int(saved["pair_id"]) != pair_id:
                raise ValueError(f"PF prediction identity mismatch: {pair_id}")
            clean, noisy = read_audio(row.clean_wav), read_audio(row.noisy_wav)
            clean_mel, noisy_mel = codec.encode(clean), codec.encode(noisy)
            if not torch.allclose(saved["clean_mel"], clean_mel, rtol=1e-4, atol=1e-4):
                raise ValueError(f"Clean Mel does not match saved PF target: {pair_id}")
            if not torch.allclose(saved["noisy_mel"], noisy_mel, rtol=1e-4, atol=1e-4):
                raise ValueError(f"Noisy Mel does not match saved PF input: {pair_id}")
            predicted = saved["predicted_mel"].float()
            direct_mse = float(torch.mean((predicted - clean_mel) ** 2))
            if not np.isclose(direct_mse, reported.loc[pair_id, "predicted_mse"], rtol=1e-4, atol=1e-5):
                raise ValueError(f"PF MSE does not match test result: {pair_id}")
            noisy_phase = codec.phase(noisy)
            pf = codec.decode(predicted, noisy_phase, len(noisy))
            imcra = denoise(noisy, Settings(sample_rate=SAMPLE_RATE))
            if pf.shape != clean.shape or imcra.shape != clean.shape:
                raise ValueError(f"Denoised waveform length mismatch: {pair_id}")
            pf_path = OUTPUT / "pf_wav" / f"pair_{pair_id:06d}.wav"
            imcra_path = OUTPUT / "imcra_wav" / f"pair_{pair_id:06d}.wav"
            sf.write(pf_path, pf, SAMPLE_RATE, subtype="FLOAT")
            sf.write(imcra_path, imcra, SAMPLE_RATE, subtype="FLOAT")
            # These controls diagnose Mel inversion and phase limitations;
            # clean Mel/phase are never used in the PF or IMCRA output.
            noisy_roundtrip = codec.decode(noisy_mel, noisy_phase, len(noisy))
            clean_roundtrip = codec.decode(clean_mel, codec.phase(clean), len(clean))
            for method, estimate, output_path in (
                ("noisy", noisy, row.noisy_wav),
                ("imcra_issa_reproduction", imcra, imcra_path),
                ("pf_inverse_mel_noisy_phase", pf, pf_path),
            ):
                output_mel = codec.encode(estimate)
                rows.append(dict(
                    pair_id=pair_id, clip_id=row.clip_id, state=row.state,
                    target_snr_db=float(row.snr_db), method=method,
                    waveform_snr_db=waveform_snr(clean, estimate),
                    segmental_snr_db=segmental_snr(clean, estimate),
                    normalized_logmel_mse=float(torch.mean((output_mel - clean_mel) ** 2)),
                    direct_pf_logmel_mse=direct_mse if method.startswith("pf_") else np.nan,
                    noisy_mel_roundtrip_snr_db=waveform_snr(clean, noisy_roundtrip),
                    clean_mel_roundtrip_snr_db=waveform_snr(clean, clean_roundtrip),
                    clean_wav=row.clean_wav, noisy_wav=row.noisy_wav,
                    output_wav=str(output_path),
                ))
            if index % 10 == 0 or index == len(test):
                print(f"Compared {index}/{len(test)} test pairs", flush=True)
    results = pd.DataFrame(rows)
    if len(results) != 270 or results.groupby("method").pair_id.nunique().min() != 90:
        raise ValueError("Incomplete three-method comparison")
    results.to_csv(OUTPUT / "per_pair.csv", index=False)
    summary = results.groupby("method", as_index=False).agg(
        n=("pair_id", "size"), waveform_snr_db=("waveform_snr_db", "mean"),
        segmental_snr_db=("segmental_snr_db", "mean"),
        normalized_logmel_mse=("normalized_logmel_mse", "mean"),
    )
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    by_snr = results.groupby(["target_snr_db", "method"], as_index=False).agg(
        n=("pair_id", "size"), waveform_snr_db=("waveform_snr_db", "mean"),
        segmental_snr_db=("segmental_snr_db", "mean"),
        normalized_logmel_mse=("normalized_logmel_mse", "mean"),
    )
    by_snr.to_csv(OUTPUT / "by_snr.csv", index=False)
    (OUTPUT / "config.json").write_text(json.dumps(dict(
        experiment="Same 90 held-out Data A Gaussian-noise pairs for all methods",
        manifest_sha256=hashlib.sha256((DATA / "mel_pairs_manifest.csv").read_bytes()).hexdigest(),
        pf_checkpoint=str(RUN / "best.pt"),
        pf_reconstruction="InverseMelScale gels, HTK, nonnegative power, noisy STFT phase, Hann ISTFT; no gain or peak normalization",
        imcra_issa="Documented reproduction in imcra_issa.py with Settings(sample_rate=44100)",
        waveform_snr="10 log10((mean(clean^2)+1e-12)/(mean((estimate-clean)^2)+1e-12)); average clip dB",
        segmental_snr=f"Mean frame SNR using {FRAME_LENGTH} nonoverlapping samples, no clipping; average clip dB",
        normalized_logmel="Same training normalization and 128-bin/2048-FFT/512-hop frontend",
        sample_rate=SAMPLE_RATE, torch_version=torch.__version__, torchaudio_version=torchaudio.__version__,
    ), indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
