"""Decide when a reading may be called stable. Pure logic with given times."""

from dataclasses import dataclass

import numpy as np

from .models import LiveSettings, State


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
