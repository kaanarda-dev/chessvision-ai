"""Explicit weights drawn from a private generator."""

import torch
from torch import nn


def initialize(model: nn.Module, seed: int) -> nn.Module:
    """Kaiming normal convolutions, identity BatchNorm and a small linear head.

    Convolutions use std = sqrt(2 / fan_out). The factor 2 compensates for ReLU
    removing about half of the signal. The head uses std 0.01 and zero bias, so
    first predictions are nearly uniform and the initial loss is close to ln(13).
    """
    rng = torch.Generator().manual_seed(seed)
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(
                module.weight, mode="fan_out", nonlinearity="relu", generator=rng
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01, generator=rng)
            nn.init.zeros_(module.bias)
    return model
