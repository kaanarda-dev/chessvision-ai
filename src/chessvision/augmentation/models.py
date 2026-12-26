"""Typed configuration and trace for one view. Input and output are always RGB."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

PHOTO = ("brightness", "contrast", "gamma", "saturation", "hue")
GEOMETRY = ("move", "scale", "rotation", "crop")
DEGRADE = ("blur", "noise", "resolution", "jpeg")
OPS = ("highlight",) + GEOMETRY + PHOTO + DEGRADE
NAMES = ("none", "light", "standard", "strong", "localization", "degradation")


@dataclass(frozen=True)
class Config:
    name: str = "standard"
    unchanged: float = 0.15
    limit: int = 3
    max_degradations: int = 1
    retries: int = 2
    strength: float = 1.0
    shift: int = 2
    zoom: float = 0.05
    degrees: float = 0.0
    hue: float = 3.0
    noise: float = 4.0
    min_quality: int = 75
    min_size: int = 40
    probabilities: dict[str, float] = field(
        default_factory=lambda: {
            "brightness": 0.32,
            "contrast": 0.28,
            "gamma": 0.18,
            "saturation": 0.18,
            "hue": 0.08,
            "move": 0.32,
            "scale": 0.22,
            "crop": 0.08,
            "highlight": 0.15,
            "noise": 0.1,
            "blur": 0.1,
            "jpeg": 0.13,
            "resolution": 0.15,
        }
    )

    def __post_init__(self):
        if self.name not in NAMES or not isinstance(self.probabilities, dict):
            raise ValueError("Invalid preset or probability map")
        if set(self.probabilities) - set(OPS):
            raise ValueError("Unsupported transform")

        def check(v, lo, hi, integer=False):
            if (
                type(v) not in (float, int)
                or integer
                and type(v) is not int
                or not isfinite(v)
                or not lo <= v <= hi
            ):
                raise ValueError(f"Expected {lo}..{hi}, got {v}")

        for n in [*self.probabilities.values(), self.unchanged, self.strength]:
            check(n, 0, 1)
        for n, lo, hi in (
            (self.limit, 1, 5),
            (self.max_degradations, 0, 2),
            (self.retries, 0, 4),
            (self.shift, 0, 2),
            (self.min_quality, 75, 100),
            (self.min_size, 40, 64),
        ):
            check(n, lo, hi, True)
        for n, hi in (
            (self.zoom, 0.05),
            (self.degrees, 3),
            (self.hue, 5),
            (self.noise, 4),
        ):
            check(n, 0, hi)


@dataclass
class Result:
    image: np.ndarray
    class_id: int
    seed: int
    operations: dict = field(default_factory=dict)
    rejected: list[str] = field(default_factory=list)
    status: str = "unchanged"
    retention: float | None = None
    skipped: tuple[str, ...] = ()
    valid: bool = True

    @property
    def border_method(self):
        return (
            "median RGB perimeter"
            if set(self.operations).intersection(GEOMETRY)
            else None
        )
