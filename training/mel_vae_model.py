import torch.nn as nn


class SmallMelVAE(nn.Module):
    def __init__(self, latent_channels=16):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, latent_channels, 3, 1, 1),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 3, 1, 1),
        )

    def encode(self, mel):
        return self.encoder(mel)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, mel):
        z = self.encode(mel)
        recon = self.decode(z)
        return recon, z