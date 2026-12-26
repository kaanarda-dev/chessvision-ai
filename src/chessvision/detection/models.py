"""Configuration and frame-local, half-open pixel geometry."""

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Self

type Box = tuple[int, int, int, int]


def corners(box: Box) -> tuple[tuple[int, int], ...]:
    x, y, w, h = box
    return ((x, y), (x + w, y), (x + w, y + h), (x, y + h))


def translate(box: Box, left: int, top: int) -> Box:
    x, y, w, h = box
    return x + left, y + top, w, h


def scale_box(box: Box, source: tuple[int, int], target: tuple[int, int]) -> Box:
    """Scale both edges, using (width, height) for each coordinate space."""
    x, y, w, h = box
    sx, sy = target[0] / source[0], target[1] / source[1]
    a, b = round(x * sx), round(y * sy)
    return a, b, round((x + w) * sx) - a, round((y + h) * sy) - b


def iou(a: Box, b: Box) -> float:
    x, y, w, h = a
    u, v, s, t = b
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    union = w * h + s * t - intersection
    return intersection / union if union else 0.0


WEIGHTS = dict(shape=0.1, grid=0.25, alternating=0.35, periodicity=0.15, boundary=0.15)


@dataclass(frozen=True)
class DetectionConfig:
    enabled: bool = False
    debug: bool = False
    min_size: int = 80
    max_size: int | None = None
    aspect_tolerance: float = 0.06
    acceptance: float = 0.78
    rejection: float = 0.65
    interval_ms: int = 350
    validation_ms: int = 120
    max_misses: int = 2
    candidate_limit: int = 16
    weights: dict[str, float] = field(default_factory=WEIGHTS.copy)

    @classmethod
    def from_mapping(cls, values: dict) -> Self:
        if (
            not isinstance(values, dict)
            or set(values) - cls.__dataclass_fields__.keys()
        ):
            raise ValueError("Unknown or malformed detection settings")
        return cls(**values)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool or type(self.debug) is not bool:
            raise ValueError("detection.enabled and debug must be booleans")
        for key, lo, hi in (
            ("min_size", 32, 100000),
            ("interval_ms", 1, 60000),
            ("validation_ms", 1, 60000),
            ("max_misses", 1, 100),
            ("candidate_limit", 1, 128),
        ):
            val = getattr(self, key)
            if type(val) is not int or not lo <= val <= hi:
                raise ValueError(f"detection.{key} must be an integer in {lo}..{hi}")
        if self.max_size is not None and (
            type(self.max_size) is not int or self.max_size < self.min_size
        ):
            raise ValueError("detection.max_size must be null or >= min_size")
        if not isinstance(self.weights, dict) or self.weights.keys() != WEIGHTS.keys():
            raise ValueError(f"detection.weights requires {list(WEIGHTS)}")
        for value in (
            self.aspect_tolerance,
            self.acceptance,
            self.rejection,
            *self.weights.values(),
        ):
            if (
                type(value) not in (int, float)
                or not 0 <= value <= 1
                or not isfinite(value)
            ):
                raise ValueError("Detection scores and weights must be in [0,1]")
        if (
            not 0 < self.aspect_tolerance <= 0.3
            or self.rejection >= self.acceptance
            or not sum(self.weights.values())
        ):
            raise ValueError("Invalid detection tolerance, thresholds or zero weights")


@dataclass(frozen=True)
class Candidate:
    box: Box
    method: str
    score: float
    scores: dict[str, float]
    reason: str | None


@dataclass(frozen=True)
class DetectionResult:
    bounding_box: Box | None
    confidence_score: float
    detection_time_ms: float
    detection_method: str
    diagnostic_scores: dict[str, float]
    rejection_reason: str | None
    candidates: tuple[Candidate, ...]

    @property
    def detected(self) -> bool:
        return self.bounding_box is not None

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def corners(self) -> tuple[tuple[int, int], ...]:
        return corners(self.bounding_box) if self.bounding_box else ()

    @property
    def estimated_square_size(self) -> float:
        return (self.width + self.height) / 16

    @property
    def x(self) -> int | None:
        return self.bounding_box[0] if self.bounding_box else None

    @property
    def y(self) -> int | None:
        return self.bounding_box[1] if self.bounding_box else None

    @property
    def width(self) -> int:
        return self.bounding_box[2] if self.bounding_box else 0

    @property
    def height(self) -> int:
        return self.bounding_box[3] if self.bounding_box else 0

    def to_dict(self) -> dict:
        return dict(
            asdict(self),
            detected=self.detected,
            x=self.x,
            y=self.y,
            width=self.width,
            height=self.height,
            corners=self.corners,
            estimated_square_size=self.estimated_square_size,
            candidate_count=self.candidate_count,
        )
