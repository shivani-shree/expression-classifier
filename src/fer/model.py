"""A small CNN for 48x48 grayscale face images, trained from scratch.

No pretrained weights: every parameter starts random and is learned only
from FER-2013.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from fer import config


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two 3x3 convs + BatchNorm + ReLU, then halve the spatial size.

    Two stacked 3x3 convs see a 5x5 area with fewer parameters than one 5x5.
    bias=False because BatchNorm already adds its own shift.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """3 conv blocks (48->24->12->6) followed by a small classifier head.

    Kept deliberately small (~1.3M parameters): FER-2013 has only ~28k training
    images, and a bigger network mostly overfits them.
    """

    def __init__(self, num_classes: int = config.NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
        )
        side = config.IMAGE_SIZE // 8  # three 2x poolings -> 48 / 8 = 6
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * side * side, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),  # raw scores (logits); softmax is applied later
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Explicit random initialization (Kaiming suits ReLU networks)."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: nn.Module, path: str | Path = config.MODEL_PATH) -> None:
    """Save weights plus the metadata needed to use them correctly later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": config.CLASS_NAMES,
            "image_size": config.IMAGE_SIZE,
        },
        path,
    )


def load_model(
    path: str | Path = config.MODEL_PATH, device: str | torch.device = "cpu"
) -> SmallCNN:
    """Load a trained model in eval mode, or explain how to create one."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}.\n"
            "Train one first with:  python -m fer.train"
        )
    # weights_only=True refuses to unpickle arbitrary code; our file only holds
    # tensors, strings and numbers, so it loads fine.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = SmallCNN(num_classes=len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()  # turns off dropout and fixes BatchNorm for prediction
    return model


if __name__ == "__main__":
    # Sanity check: python -m fer.model
    net = SmallCNN()
    fake_batch = torch.randn(4, 1, config.IMAGE_SIZE, config.IMAGE_SIZE)
    out = net(fake_batch)
    print(f"Output shape: {tuple(out.shape)}  (expected (4, {config.NUM_CLASSES}))")
    print(f"Trainable parameters: {count_parameters(net):,}")