import torch
import torch.nn as nn


class KeywordCNN(nn.Module):
    """Lightweight 2D CNN for 1-second keyword spotting on log-Mel spectrograms."""

    def __init__(self, num_classes: int = 7, base_channels: int = 32, dropout: float = 0.25):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.features = nn.Sequential(
            # Block 1: (B, 1, 40, 101) -> (B, c1, 20, 50)
            nn.Conv2d(1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: (B, c1, 20, 50) -> (B, c2, 10, 25)
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: (B, c2, 10, 25) -> (B, c3, 5, 12)
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4: (B, c3, 5, 12) -> (B, c3, 5, 12)
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )

        # Global Average Pooling -> (B, c3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = KeywordCNN(num_classes=7)
    dummy_spec = torch.randn(2, 1, 40, 101)
    out = model(dummy_spec)
    print(f"Output shape: {out.shape}")
    print(f"Trainable parameters: {count_parameters(model):,}")
