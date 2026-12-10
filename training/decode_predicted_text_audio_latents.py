from pathlib import Path
import torch
import soundfile as sf

try:
    from dacvae import DACVAE
except ImportError as e:
    raise ImportError(
        "dacvae is not installed. Install it with:\n"
        "pip install git+https://github.com/facebookresearch/dacvae\n"
    ) from e


class DACVAEAudioTokenizer:
    def __init__(self, model_name="facebook/dacvae-watermarked", device=None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DACVAE.load(model_name).to(self.device)
        self.model.eval()
        self.sample_rate = int(self.model.sample_rate)

    def decode_latent_tensor(self, latent: torch.Tensor) -> torch.Tensor:
        latent = latent.to(self.device)
        with torch.inference_mode():
            decoded = self.model.decode(latent)

        if torch.is_tensor(decoded):
            audio = decoded
        else:
            audio = decoded.audio_values if hasattr(decoded, "audio_values") else decoded[0]

        return audio.detach().cpu()


def main():
    pred_path = Path(
        "/home/e_923594227/somethinggood/good2/Pyramid-Flow/finetune_data/bark/predicted_audio_latents_text/2mJbGx5D-zA_150_160_pred_audio_latent_from_text.pt"
    )

    out_dir = Path(
        "/home/e_923594227/somethinggood/good2/Pyramid-Flow/finetune_data/bark/decoded_predicted_audio"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    pkg = torch.load(pred_path, map_location="cpu")
    pred_audio_latent = pkg["pred_audio_latent"]   # [1,128,146]

    tokenizer = DACVAEAudioTokenizer()

    decoded_audio = tokenizer.decode_latent_tensor(pred_audio_latent)

    out_wav = out_dir / f"{pkg['sample_id']}_decoded_from_predicted_text_latent.wav"
    sf.write(out_wav, decoded_audio.squeeze().numpy(), tokenizer.sample_rate)

    print("Loaded predicted latent from:", pred_path)
    print("Predicted latent shape:", pred_audio_latent.shape, pred_audio_latent.dtype)
    print("Saved decoded audio to:", out_wav)
    print("Sample rate:", tokenizer.sample_rate)


if __name__ == "__main__":
    main()