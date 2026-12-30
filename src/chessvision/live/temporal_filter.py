"""Decide when a reading may be called stable. Pure logic with given times."""

from dataclasses import dataclass, replace

import numpy as np

from .models import LiveSettings, State
from .overlay import Evidence, Grade


@dataclass
class TemporalFilter:
    """A reading must repeat, rest on screen and raise no doubt.

    The filter never edits a reading. It only says how long the same one held.
    """

    settings: LiveSettings

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self.candidate: np.ndarray | None = None
        self.count, self.since, self.state = 0, 0.0, State.SEARCHING

    def update(self, ids: np.ndarray, doubt: bool, moving: bool, now: float) -> State:
        """doubt: any uncertain square. moving: the picture itself changed."""
        first = self.candidate is None
        same = not first and np.array_equal(ids, self.candidate)
        if same and not doubt and self.state is State.STABLE:
            return self.state  # A highlight does not make a true reading old.
        self.candidate = ids
        if doubt or moving or not same:
            self.count, self.since = 0 if doubt else 1, now
            self.state = State.DETECTED if first and not doubt else State.UNSTABLE
            return self.state
        if not self.count:  # The last doubt has just gone.
            self.since = now
        self.count += 1
        ready = (
            self.count >= self.settings.stable_frames
            and round(1000 * (now - self.since), 3) >= self.settings.stable_ms
        )
        self.state = State.STABLE if ready else State.ANALYZING
        return self.state


@dataclass
class EvidenceFilter:
    """Repeat a doubtful reading before it may serve as evidence.

    Badges may blink and a cursor may tremble, so only changes of the squares
    without any objection start the waiting time again.
    """

    settings: LiveSettings

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self.last: Evidence | None = None
        self.since, self.count, self.key = 0.0, 0, b""

    def touch(self, changed: np.ndarray) -> None:
        """Pixels changed on screen, also between two examinations."""
        if self.last is not None:
            still = (self.last.grades == Grade.CLEAR) & ~self.last.marked
            if (changed & still).any():
                self._doubt()

    def _doubt(self) -> None:
        self.count, self.last = 0, replace(self.last, steady=False)

    def compare(self, ids: np.ndarray) -> None:
        """A new reading must not lean on the evidence of an older one."""
        if self.last is not None:
            seen = self.last.grades != Grade.HIDDEN
            if (ids != self.last.ids)[seen].any():
                self._doubt()

    def update(self, found: Evidence, now: float) -> Evidence:
        visible = np.where(found.grades == Grade.HIDDEN, -1, found.ids)
        key = visible.astype(np.int8).tobytes()
        if key != self.key or not self.count:
            self.key, self.count, self.since = key, 0, now
        self.count += 1
        waited = round(1000 * (now - self.since), 3)
        steady = self.count >= 3 and waited >= self.settings.assist_ms
        self.last = replace(found, steady=steady)
        return self.last
