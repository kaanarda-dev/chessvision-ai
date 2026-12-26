"""Profiles and optional YAML overrides."""

from dataclasses import replace
from pathlib import Path

import yaml

from .models import Config

PRESETS = {
    "none": Config("none", 1, probabilities={}),
    "light": Config(
        "light",
        0.38,
        2,
        strength=0.48,
        shift=1,
        probabilities={"move": 0.23, "brightness": 0.3, "contrast": 0.27},
    ),
    "standard": Config(),
    "strong": Config(
        "strong",
        0.04,
        5,
        2,
        degrees=3,
        probabilities={
            **{k: min(1, v * 1.65) for k, v in Config().probabilities.items()},
            "rotation": 0.2,
        },
    ),
    "localization": Config(
        "localization",
        0.08,
        2,
        probabilities={"move": 0.85, "scale": 0.58, "crop": 0.28},
    ),
    "degradation": Config(
        "degradation",
        0.08,
        2,
        2,
        probabilities={"blur": 0.25, "resolution": 0.55, "jpeg": 0.55, "noise": 0.29},
    ),
}


def preset(name: str = "standard", path: Path | None = None) -> Config:
    base = PRESETS[name.lower()]
    config = replace(base, probabilities=base.probabilities.copy())
    if not path:
        return config
    overrides = yaml.safe_load(path.read_text(encoding="utf8"))["augmentation"]
    if not isinstance(overrides, dict) or overrides.keys() - PRESETS.keys():
        raise ValueError("Unknown preset section")
    params = dict(overrides.get(config.name, {}))
    if "name" in params:
        raise ValueError("Cannot rename a preset")
    if "probabilities" in params:
        params["probabilities"] = {**config.probabilities, **params["probabilities"]}
    return replace(config, **params)
