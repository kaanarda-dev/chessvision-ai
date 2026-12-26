"""Settings and immutable results of the live pipeline. No PyTorch, no window."""

from dataclasses import dataclass, field, fields
from enum import StrEnum
from math import isfinite
from pathlib import Path

import numpy as np
import yaml

from chessvision.dataset.classes import CLASSES
from chessvision.detection.models import Box
from chessvision.processing.image_converter import Image

BACKENDS = ("specialist", "template")
DEVICES = ("auto", "cuda", "cpu")


class State(StrEnum):
    SEARCHING = "SEARCHING"
    DETECTED = "DETECTED"
    ANALYZING = "ANALYZING"
    UNSTABLE = "UNSTABLE"
    STABLE = "STABLE"
    LOST = "LOST"
    PAUSED = "PAUSED"


@dataclass(frozen=True)
class LiveSettings:
    """Experimental starting values, adjustable in config.yaml under live."""

    backend: str = "specialist"
    device: str = "auto"
    monitor: int | None = None  # None selects the primary monitor.
    fps: int = 30
    stable_frames: int = 3
    stable_ms: int = 150
    stale_ms: int = 1500
    search_ms: int = 100
    validation_ms: int = 120
    min_confidence: float = 0.90
    min_separation: float = 0.50
    pixel_change: float = 12.0
    share_change: float = 0.01
    redetect_share: float = 0.5
    edge_share: float = 0.10
    min_overlap: float = 0.78
    assist_ms: int = 500  # A doubtful reading must rest this long to be evidence.

    def __post_init__(self):
        if self.backend not in BACKENDS or self.device not in DEVICES:
            raise ValueError("live.backend or live.device is unknown")
        if self.monitor is not None and (
            type(self.monitor) is not int or self.monitor < 1
        ):
            raise ValueError("live.monitor must be null or an index from 1")
        for name, low, high in (
            ("fps", 1, 240),
            ("stable_frames", 1, 100),
            ("stable_ms", 0, 10_000),
            ("stale_ms", 0, 60_000),
            ("search_ms", 0, 60_000),
            ("validation_ms", 0, 60_000),
            ("assist_ms", 100, 60_000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"live.{name} must be an integer in {low}..{high}")
        for name, high in (
            ("min_confidence", 1),
            ("min_separation", 1),
            ("pixel_change", 255),
            ("share_change", 1),
            ("redetect_share", 1),
            ("edge_share", 1),
            ("min_overlap", 1),
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not isfinite(value)
                or not 0 <= value <= high
            ):
                raise ValueError(f"live.{name} must be a number in 0..{high}")

    @classmethod
    def from_mapping(cls, raw) -> "LiveSettings":
        if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown or malformed live settings")
        return cls(**raw)


def load_settings(path: Path = Path("config.yaml")) -> LiveSettings:
    """Read only the live section, so other settings keep their own checks."""
    if not path.is_file():
        return LiveSettings()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Cannot load {path}: {exc}") from exc
    return LiveSettings.from_mapping(raw.get("live", {}))


@dataclass(frozen=True, eq=False)
class Inference:
    """64 predictions in visual order.

    score is the largest Softmax value of a network, or the separation of the
    best template from the next class. Neither is a probability of being right.
    """

    ids: np.ndarray
    score: np.ndarray
    second: np.ndarray
    margin: np.ndarray
    entropy: np.ndarray | None
    kind: str
    preprocess_ms: float
    inference_ms: float
    top: np.ndarray | None = None  # (64, 3) class numbers, best first.
    top_score: np.ndarray | None = None  # Softmax values, or template costs.


@dataclass(frozen=True)
class SquarePrediction:
    square: str
    class_id: int
    piece: str
    color: str | None
    confidence: float
    second: str
    margin: float
    entropy: float | None
    box: Box
    uncertain: tuple[str, ...]
    stable: bool
    changed: bool
    frame_id: int
    top: tuple[tuple[str, float], ...] = ()
    grade: str = "clear"  # clear, partly or hidden


@dataclass(frozen=True, eq=False)
class Frame:
    """One picture. epoch changes with region, orientation, backend and reset."""

    image: Image = field(repr=False)
    id: int
    time: float
    epoch: int = 0


def piece_name(class_id: int) -> tuple[str, str | None]:
    """('knight', 'white') or ('empty', None)."""
    if class_id == 0:
        return "empty", None
    color, piece = CLASSES[class_id].name.split("_")
    return piece, color
