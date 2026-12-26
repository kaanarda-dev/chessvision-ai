"""AdamW parameter groups and the cosine schedule."""

import torch
from torch import nn

from ..core.configuration import TrainingConfig


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Decay convolution and linear weights only.

    Every trainable parameter must be placed exactly once. An unknown layer type
    raises an error instead of silently receiving one of the two policies.
    """
    decay, exempt = [], []
    for prefix, module in model.named_modules():
        for name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            full = f"{prefix}.{name}" if prefix else name
            if name == "bias" or isinstance(module, nn.BatchNorm2d):
                exempt.append((full, parameter))
            elif isinstance(module, (nn.Conv2d, nn.Linear)) and name == "weight":
                decay.append((full, parameter))
            else:
                raise ValueError(f"No weight decay rule for parameter {full}")
    groups = [
        dict(
            name=label,
            params=[p for _, p in items],
            parameter_names=[n for n, _ in items],
            weight_decay=value,
        )
        for label, items, value in (
            ("decay", decay, weight_decay),
            ("no_decay", exempt, 0.0),
        )
    ]
    placed = [id(p) for g in groups for p in g["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(placed) != len(set(placed)) or set(placed) != expected:
        raise ValueError("Every trainable parameter needs exactly one group")
    return groups


def describe_groups(groups: list[dict]) -> list[dict]:
    return [
        dict(
            name=g["name"],
            weight_decay=g["weight_decay"],
            tensors=len(g["params"]),
            parameters=sum(p.numel() for p in g["params"]),
            names=list(g["parameter_names"]),
        )
        for g in groups
    ]


def build_optimizer(model: nn.Module, config: TrainingConfig):
    """Return fresh AdamW and CosineAnnealingLR instances."""
    groups = parameter_groups(model, config.weight_decay)
    optimizer = torch.optim.AdamW(
        [
            {k: v for k, v in group.items() if k != "parameter_names"}
            for group in groups
        ],
        lr=config.learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.t_max, eta_min=config.eta_min
    )
    return optimizer, scheduler, describe_groups(groups)
