"""The published reading. Raw, candidate and confirmed boards stay separate."""

from dataclasses import dataclass, field

import numpy as np

from chessvision.detection.models import Box

from .models import SquarePrediction, State
from .overlay import Evidence


@dataclass(frozen=True, eq=False)
class BoardState:
    """Everything known about one frame. Only confirmed is a trusted position."""

    state: State
    frame_id: int = -1
    time: float = 0.0
    epoch: int = 0
    orientation: str = "white"
    box: Box | None = None
    detection_confidence: float | None = None
    raw: np.ndarray | None = None
    candidate: np.ndarray | None = None
    last_stable: np.ndarray | None = None
    last_stable_time: float | None = None
    previous_stable: np.ndarray | None = None
    stable_updates: int = 0
    squares: tuple[SquarePrediction, ...] = ()
    changed: tuple[str, ...] = ()
    recognition_confidence: float | None = None
    kind: str = "softmax"
    warnings: tuple[str, ...] = ()
    evidence: Evidence | None = None  # Of a doubtful reading. Never confirmed.
    message: str = ""
    inferred: bool = False
    detected_now: bool = False
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def confirmed(self) -> np.ndarray | None:
        """The stable reading of this very frame, otherwise None."""
        return self.last_stable if self.state is State.STABLE else None

    @property
    def uncertain(self) -> tuple[SquarePrediction, ...]:
        return tuple(s for s in self.squares if s.uncertain)

    @property
    def pieces(self) -> int:
        return 0 if self.raw is None else int((self.raw > 0).sum())

    def square(self, name: str) -> SquarePrediction | None:
        return next((s for s in self.squares if s.square == name), None)


@dataclass
class StableHistory:
    """The last two confirmed boards, forgotten when they become too old."""

    stale_ms: int
    last: np.ndarray | None = None
    previous: np.ndarray | None = None
    time: float | None = None
    updates: int = 0

    def reset(self) -> None:
        self.last = self.previous = self.time = None

    def confirm(self, ids: np.ndarray, now: float) -> None:
        if self.last is None or not np.array_equal(ids, self.last):
            self.previous = self.last
            self.last = ids.copy()
            self.last.flags.writeable = False
            self.updates += 1
        self.time = now

    def expire(self, now: float) -> None:
        if self.time is not None and 1000 * (now - self.time) > self.stale_ms:
            self.reset()
