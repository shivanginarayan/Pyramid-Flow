"""Evaluate PF + inverse-Mel/noisy-phase reconstruction on the existing test set.

Clean waveforms are scoring targets only. The clean-phase round-trip control
is a separate diagnostic and never contributes to the PF reconstruction.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_audio, load_pairs, mse, snr_db, waveform_to_norm_logmel
from config import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, LOG_EPS, NORM_STATS, PAIR_MANIFEST, PF_TEST_RESULTS


class Reconstruction:
    def __init__(self):
        self.stats = json.loads(NORM_STATS.read_text())
        self.window = torch.hann_window(N_FFT)
        self.inverse = torchaudio.transforms.InverseMelScale(
            n_stft=N_FFT // 2 + 1, n_mels=N_MELS, sample_rate=SAMPLE_RATE,
            f_min=0.0, f_max=SAMPLE_RATE / 2, norm=None, mel_scale="htk", driver="gels",
        )

    def phase(self, waveform):
        spectrum = torch.stft(
            torch.from_numpy(waveform), n_fft=N_FFT, hop_length=HOP_LENGTH,
            win_length=N_FFT, window=self.window, center=True, pad_mode="reflect",
            normalized=False, onesided=True, return_complex=True,
        )
        return torch.polar(torch.ones_like(spectrum.real), torch.angle(spectrum))

    def decode(self, normalized_mel, phase, length):
        normalized_mel = torch.as_tensor(normalized_mel, dtype=torch.float32)
        if tuple(normalized_mel.shape) != (N_MELS, phase.shape[-1]):
            raise ValueError("Prediction and phase frame counts do not agree")
        mel = torch.clamp(
            torch.exp(normalized_mel * self.stats["global_std"] + self.stats["global_mean"]) - LOG_EPS,
            min=0,
        )
        if not torch.isfinite(mel).all():
            raise ValueError("Non-finite Mel power; refusing to silently clip prediction")
        power = self.inverse(mel)
        waveform = torch.istft(
            torch.sqrt(power) * phase, n_fft=N_FFT, hop_length=HOP_LENGTH,
            win_length=N_FFT, window=self.window, center=True, normalized=False,
            onesided=True, length=length,
        ).numpy()
        if not np.isfinite(waveform).all():
            raise ValueError("Non-finite reconstructed waveform")
        return waveform


def main():
    torch.set_num_threads(1)
    source = HERE.parent / "2d_cnn_classifier/pf_predictions"
    pairs = load_pairs("test")
    reported = pd.read_csv(PF_TEST_RESULTS).set_index("pair_id")
    if len(pairs) != 159 or set(pairs.pair_id) != set(reported.index):
        raise ValueError("PF results and test manifest identities disagree")
    decoder = Reconstruction()
    output = HERE / "pf_waveform_snr"
    (output / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for index, row in pairs.iterrows():
            pair_id = int(row.pair_id)
            prediction_path = source / f"pair_{pair_id:06d}_prediction.pt"
            saved = torch.load(prediction_path, map_location="cpu", weights_only=True)
            if int(saved["pair_id"]) != pair_id:
                raise ValueError(f"Prediction identity mismatch: {prediction_path}")
            clean, noisy = load_audio(row.clean_output_path), load_audio(row.noisy_output_path)
            clean_mel, noisy_mel = waveform_to_norm_logmel(clean), waveform_to_norm_logmel(noisy)
            for key, actual in (("clean_mel", clean_mel), ("noisy_mel", noisy_mel)):
                if not np.allclose(saved[key].numpy(), actual, rtol=1e-4, atol=1e-4):
                    raise ValueError(f"Saved {key} disagrees with waveform frontend: pair {pair_id}")
            predicted = saved["predicted_mel"].numpy()
            direct_mse = mse(predicted, clean_mel)
            if not np.isclose(direct_mse, reported.loc[pair_id, "predicted_mse"], rtol=1e-4, atol=1e-5):
                raise ValueError(f"PF prediction differs from reported score: pair {pair_id}")
            noisy_phase = decoder.phase(noisy)
            reconstructed = decoder.decode(predicted, noisy_phase, len(noisy))
            noisy_control = decoder.decode(noisy_mel, noisy_phase, len(noisy))
            clean_control = decoder.decode(clean_mel, decoder.phase(clean), len(clean))
            out_wav = output / "wav" / f"pair_{pair_id:06d}.wav"
            # FLOAT preserves the evaluated waveform without clipping or rescaling.
            sf.write(out_wav, reconstructed, SAMPLE_RATE, subtype="FLOAT")
            input_snr = snr_db(clean, noisy)
            output_snr = snr_db(clean, reconstructed)
            rows.append(dict(
                pair_id=pair_id, sample_id=int(row.sample_id), state=row.state,
                noise_class=row.noise_class, snr_db=row.snr_db_requested,
                clean_path=row.clean_output_path, noisy_path=row.noisy_output_path,
                prediction_path=str(prediction_path),
                prediction_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                noisy_mel_mse=mse(noisy_mel, clean_mel), direct_pf_mel_mse=direct_mse,
                denoised_mel_mse=mse(waveform_to_norm_logmel(reconstructed), clean_mel),
                noisy_snr_db=input_snr, denoised_snr_db=output_snr,
                snr_improvement_db=output_snr-input_snr,
                noisy_mel_roundtrip_snr_db=snr_db(clean, noisy_control),
                clean_mel_roundtrip_snr_db=snr_db(clean, clean_control),
                output_wav=str(out_wav),
            ))
            if (index + 1) % 20 == 0 or index + 1 == len(pairs):
                print(f"Reconstructed {index + 1}/{len(pairs)}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / "results.csv", index=False)
    summary = dict(
        method="PF + inverse Mel (TorchAudio gels, nonnegative clamp) + noisy phase",
        n=len(results), mean_noisy_snr_db=float(results.noisy_snr_db.mean()),
        mean_pf_reconstructed_snr_db=float(results.denoised_snr_db.mean()),
        mean_snr_gain_db=float(results.snr_improvement_db.mean()),
        improved_waveform_snr_n=int((results.snr_improvement_db > 0).sum()),
        mean_noisy_mel_roundtrip_snr_db=float(results.noisy_mel_roundtrip_snr_db.mean()),
        mean_clean_mel_roundtrip_snr_db=float(results.clean_mel_roundtrip_snr_db.mean()),
        mean_direct_pf_mel_mse=float(results.direct_pf_mel_mse.mean()),
        mean_reconstructed_waveform_mel_mse=float(results.denoised_mel_mse.mean()),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance = dict(
        source=str(source), normalization_stats=decoder.stats,
        manifest_sha256=hashlib.sha256(PAIR_MANIFEST.read_bytes()).hexdigest(),
        export_config=json.loads((source / "export_config.json").read_text()),
        torch_version=str(torch.__version__), torchaudio_version=str(torchaudio.__version__),
        reconstruction=dict(inverse_mel_driver="gels", mel_scale="htk", mel_norm=None,
                            power=2, phase="noisy observation only", window="periodic Hann",
                            center=True, length=132300, sample_rate=SAMPLE_RATE,
                            n_fft=N_FFT, hop_length=HOP_LENGTH,
                            peak_normalization=False, output_wav_subtype="FLOAT"),
        metric="10 log10((mean(clean**2)+1e-12)/(mean((estimate-clean)**2)+1e-12)); mean over clips",
    )
    (output / "config.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
