import torch
import torch.nn as nn


def conv_block(in_ch, out_ch):
    """Два згорткові шари + BatchNorm + ReLU, потім зменшення розміру вдвічі."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes=6, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 128 -> 64
            conv_block(32, 64),    # 64 -> 32
            conv_block(64, 128),   # 32 -> 16
            conv_block(128, 256),  # 16 -> 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = CustomCNN()
    out = model(torch.randn(2, 3, 128, 128))
    params = sum(p.numel() for p in model.parameters())
    print("Вихід:", out.shape)
    print(f"Параметрів: {params:,}")