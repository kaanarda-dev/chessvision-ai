"""Architecture names accepted in configuration files and checkpoints."""

import torch

from ..core.configuration import ModelConfig
from .chessvision_net import ChessVisionNetV1
from .initialization import initialize

MODELS = {"ChessVisionNetV1": ChessVisionNetV1}


def build_model(config: ModelConfig | None = None, seed: int = 42):
    """Create reproducible CPU weights without touching global random state."""
    config = config or ModelConfig()
    if config.name not in MODELS:
        raise ValueError(f"Unknown model {config.name!r}. Known: {', '.join(MODELS)}")
    with torch.random.fork_rng(devices=[]):
        model = MODELS[config.name](config)
    return initialize(model, seed)
