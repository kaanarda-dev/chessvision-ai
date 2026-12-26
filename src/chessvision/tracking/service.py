"""Run the tracker on its own thread, away from recognition and the window."""

import logging
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from threading import Condition, Thread
from time import perf_counter, time

import numpy as np

from chessvision.live.board_state import BoardState
from chessvision.live.confidence import LOW
from chessvision.live.models import State
from chessvision.live.overlay import Grade
from chessvision.live.performance import LivePerformance

from .board_converter import to_placement, visible_squares
from .events import Observation, Partial
from .settings import TrackingSettings
from .tracker import Snapshot, Tracker

log = logging.getLogger("chessvision.tracking")
TICK = 0.1


@lru_cache(maxsize=256)
def _placement(ids: bytes, dtype: str, orientation: str) -> str:
    return to_placement(np.frombuffer(ids, dtype), orientation)


def partial_of(state: BoardState, now: float) -> Partial:
    """The evidence of a doubtful board, with its reading left as it is."""
    found, side = state.evidence, state.orientation
    visible = found.grades != Grade.HIDDEN
    high = [LOW not in s.uncertain for s in state.squares]
    return Partial(
        state.frame_id,
        now,
        to_placement(found.ids, side),
        visible_squares(visible, side),
        visible_squares(visible | high, side),
        tuple(s.square for s in state.uncertain),
        state.recognition_confidence,
    )


class TrackingService:
    """feed() and submit() only append to a bounded queue and return.

    A confirmed board is queued once. Equal boards in a row need no work.
    """

    def __init__(self, settings: TrackingSettings | None = None):
        self.settings = settings or TrackingSettings()
        self.tracker = Tracker(self.settings)
        self.stats = LivePerformance(window=2000)
        self.snapshot: Snapshot = self.tracker.snapshot()
        self.notice: tuple[int, str, bool] = (0, "", False)  # number, text, failed
        self.dropped = 0
        # Steady like perf_counter, readable like a date in session files.
        self._offset = time() - perf_counter()
        self._ready = Condition()
        self._boards: deque[Observation | Partial] = deque()
        self._commands: deque[Callable] = deque()
        self._visual, self._shown = (State.PAUSED, 0.0, None), None
        self._part: Partial | None = None
        self._queued: tuple | None = None
        self._closed = self._busy = False
        self._thread = Thread(target=self._run, name="live-tracking", daemon=True)
        self._thread.start()

    def now(self) -> float:
        return perf_counter() + self._offset

    # Called by other threads.

    def feed(self, state: BoardState) -> None:
        """Every published reading. Unconfirmed ones only update the status."""
        now = self.now()
        observation = None
        if state.state in (State.LOST, State.SEARCHING, State.PAUSED):
            self._queued = None  # The next confirmed board is judged again.
        if (ids := state.confirmed) is not None:
            place = _placement(ids.tobytes(), ids.dtype.str, state.orientation)
            if (state.epoch, place) != self._queued:
                self._queued = state.epoch, place
                observation = Observation(
                    state.frame_id, now, place, state.recognition_confidence
                )
        part = None
        if state.evidence is not None and state.evidence.steady:
            part = partial_of(state, now)
            old = self._part
            if old and (old.placement, old.visible, old.sure) == (
                part.placement, part.visible, part.sure
            ):  # fmt: skip
                part = old  # Nothing new to judge.
            else:
                # The confirmed board before it may come back after this one.
                self._queued, observation = None, part
        self._part = part
        with self._ready:
            changed = (state.state, part) != (self._visual[0], self._visual[2])
            self._visual = state.state, now, part
            if observation is not None:
                if len(self._boards) >= self.settings.queue:
                    self._boards.popleft()
                    self.dropped += 1
                self._boards.append(observation)
            if changed or observation is not None:
                self._ready.notify()

    def submit(self, command: Callable[[Tracker], str | None]) -> None:
        """Run a user command between two readings. Its text becomes a notice."""
        with self._ready:
            self._commands.append(command)
            self._ready.notify()

    def flush(self, seconds: float = 10) -> None:
        """Wait until everything queued so far is done. For tests and tools."""
        with self._ready:
            done = self._ready.wait_for(
                lambda: (
                    self._closed or not (self._boards or self._commands or self._busy)
                ),
                seconds,
            )
        if not done:
            raise TimeoutError("Tracking did not finish")

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._ready.notify_all()
        self._thread.join(5)

    # Tracking thread.

    def _say(self, text: str, failed: bool) -> None:
        self.notice = self.notice[0] + 1, text, failed

    def _run(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(
                    lambda: self._closed or self._boards or self._commands, TICK
                )
                if self._closed:
                    return
                command = self._commands.popleft() if self._commands else None
                seen = None
                if command is None and self._boards:
                    seen = self._boards.popleft()
                visual, self._busy = self._visual, True
            try:
                self._work(command, seen, visual)
            except Exception:  # A defect here must not end recognition.
                log.exception("Tracking failed")
                self._say("Tracking failed for one reading. See the log.", True)
            finally:
                with self._ready:
                    self._busy = False
                    self._ready.notify_all()

    def _work(self, command, seen, visual) -> None:
        if command is not None:
            try:
                if text := command(self.tracker):
                    self._say(text, False)
            except (ValueError, OSError) as exc:
                self._say(str(exc), True)
        if seen is not None:
            take = self.tracker
            take = take.assist if isinstance(seen, Partial) else take.observe
            decision = take(seen)
            end = self.now()
            if decision is not None:
                name = "recovery" if decision.stage == "recovery" else "validation"
                self.stats.add(name, decision.milliseconds)
                self.stats.add("queue to result", 1000 * (end - seen.time))
                self.stats.tick("stable")
        self.tracker.look(visual[0], self.now(), visual[2])
        state = self.tracker.state(
            self.snapshot.outcome if seen is None and command is None else None
        )
        shown = state, self.tracker.sync
        if command is not None or seen is not None or shown != self._shown:
            self.snapshot = self.tracker.snapshot()
            self._shown = self.snapshot.state, self.snapshot.sync
