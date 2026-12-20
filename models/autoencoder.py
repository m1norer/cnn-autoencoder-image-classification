import torch
import torch.nn as nn


def down(in_ch, out_ch):
    """Згортка зі stride 2: розмір зменшується вдвічі."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def up(in_ch, out_ch):
    """Транспонована згортка: розмір збільшується вдвічі."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        # 128 -> 64 -> 32 -> 16 -> 8
        self.encoder = nn.Sequential(
            down(3, 32), down(32, 64), down(64, 128), down(128, 256),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, latent_dim),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 8 * 8),
            nn.ReLU(inplace=True),
        )
        # 8 -> 16 -> 32 -> 64 -> 128
        self.decoder = nn.Sequential(
            up(256, 128), up(128, 64), up(64, 32),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        x = self.decoder_fc(z).view(-1, 256, 8, 8)
        return self.decoder(x)

    def forward(self, x):
        return self.decode(self.encode(x))


if __name__ == "__main__":
    model = ConvAutoencoder()
    x = torch.rand(2, 3, 128, 128)
    z = model.encode(x)
    out = model(x)
    print("Латентний вектор:", z.shape)
    print("Відновлене зображення:", out.shape)
    print(f"Параметрів: {sum(p.numel() for p in model.parameters()):,}")