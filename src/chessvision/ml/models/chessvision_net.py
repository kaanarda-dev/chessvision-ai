"""ChessVisionNetV1, a small CNN for one standardized 64x64 RGB square."""

import torch
from torch import nn

from ..core.configuration import ModelConfig
from .blocks import ConvBlock


class ChessVisionNetV1(nn.Module):
    VERSION = 1

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        a, b, c, d = self.config.channels
        self.block1 = ConvBlock(self.config.input_channels, a)
        self.block2 = ConvBlock(a, b)
        self.block3 = ConvBlock(b, c)
        self.block4 = ConvBlock(c, d, pool=False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(self.config.dropout)
        self.classifier = nn.Linear(d, self.config.classes)

    def forward(self, x):
        """Return raw logits [B, 13]. CrossEntropyLoss applies log-softmax itself."""
        size = self.config.input_size
        if x.ndim != 4 or x.shape[1:] != (self.config.input_channels, size, size):
            raise ValueError(f"Expected input [B, 3, 64, 64], got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise ValueError("Expected standardized floating-point input")
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.classifier(self.dropout(self.flatten(self.pool(x))))


def predict_probabilities(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Softmax in evaluation mode. The model's previous mode is restored."""
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            return model(x).float().softmax(dim=1)
    finally:
        model.train(training)
