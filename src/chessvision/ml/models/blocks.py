"""Convolution block shared by the four feature stages."""

from torch import nn


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm and ReLU, then optional 2x2 pooling."""

    def __init__(self, inputs: int, outputs: int, pool: bool = True):
        super().__init__()
        # BatchNorm has its own offset, so a convolution bias would be redundant.
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2) if pool else None

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        return x if self.pool is None else self.pool(x)
