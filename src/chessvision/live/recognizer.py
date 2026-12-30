"""One frame in, one BoardState out. Deterministic for given frames and times.

The recognizer opens no window and captures nothing, so live use and offline
replay run exactly the same code.
"""

from dataclasses import replace
from time import perf_counter

import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.detection.board_tracker import BoardTracker
from chessvision.detection.models import Box, DetectionConfig
from chessvision.grid import Grid, GridConfig, GridExtractor
from chessvision.grid.square_processor import batch

from .board_state import BoardState, StableHistory
from .confidence import CROSSING, uncertain, warnings
from .inference_engine import Engine
from .models import Frame, Inference, LiveSettings, SquarePrediction, State, piece_name
from .overlay import Evidence, Grade, examine
from .stability import changed_share
from .temporal_filter import EvidenceFilter, TemporalFilter

MISALIGNED = 8  # This many squares with foreign edges suggest a shifted box.
PATIENCE = 0.2  # Seconds of doubt before overlays are looked for.
EVERY = 0.1  # Seconds between two examinations of a resting picture.
MOVING = 0.3  # The same while something moves, as a blinking badge does.


class Recognizer:
    def __init__(
        self,
        engine: Engine | None,
        settings: LiveSettings | None = None,
        detection: DetectionConfig | None = None,
        orientation: str = "white",
        detect: bool = True,
    ):
        self.engine = engine
        self.settings = settings or LiveSettings()
        self.tracker = BoardTracker(detection)
        self.detect = detect
        self.filter = TemporalFilter(self.settings)
        self.evidence = EvidenceFilter(self.settings)
        self.history = StableHistory(self.settings.stale_ms)
        self.epoch, self.last_id, self.last_time = 0, -1, float("-inf")
        self.set_orientation(orientation)

    def set_orientation(self, orientation: str) -> None:
        """Chosen by the user. The software does not claim to detect it."""
        self.extractor = GridExtractor(GridConfig(orientation=orientation))
        self.orientation = orientation
        self.reset()

    def set_engine(self, engine: Engine) -> None:
        self.engine = engine
        self.reset()

    def reset(self) -> None:
        """Forget the board and every reading of it."""
        self.tracker.reset()
        self.filter.reset()
        self.history.reset()
        self._lose()
        self._searched = self._validated = float("-inf")
        self._seen = False
        self._confidence: float | None = None

    def _lose(self) -> None:
        self._box: Box | None = None
        self._crop = self._inference = self._reasons = self._squares = None
        self._doubted: float | None = None  # When the present doubt began.
        self._examined = float("-inf")
        self.evidence.reset()
        self._realigned = float("-inf")

    def _locate(self, image, now: float, share: float) -> tuple[bool, float]:
        """Update the box when needed. Returns (ran, milliseconds)."""
        s, start = self.settings, perf_counter()
        if not self.detect:
            h, w = image.shape[:2]
            square = abs(w - h) <= self.tracker.detector.config.aspect_tolerance * max(
                w, h
            )
            self._box = (0, 0, w, h) if square and min(w, h) >= 80 else None
            self._confidence = None
            return False, 0.0
        if self._box is None:
            if 1000 * (now - self._searched) < s.search_ms:
                return False, 0.0
        elif share == 0 or (
            share < s.redetect_share
            and 1000 * (now - self._validated) < s.validation_ms
        ):
            return False, 0.0
        elif share >= s.redetect_share:
            # A slightly shifted board still passes validation of the old box.
            self.tracker.reset()
        found = self.tracker.update(image)
        self._searched = self._validated = now
        self._box = found.bounding_box
        self._confidence = found.confidence_score if found.detected else None
        return True, 1000 * (perf_counter() - start)

    def _missing(self, frame: Frame, ran: bool, timings: dict) -> BoardState:
        self.filter.reset()
        self._lose()
        self.history.expire(frame.time)
        if self.history.last is None:
            self._seen = False
        message = ""
        if not self.detect:
            message = "Region must be a square around the board"
        return BoardState(
            State.LOST if self._seen else State.SEARCHING,
            frame.id,
            frame.time,
            frame.epoch,
            self.orientation,
            last_stable=self.history.last,
            last_stable_time=self.history.time,
            previous_stable=self.history.previous,
            stable_updates=self.history.updates,
            message=message,
            detected_now=ran,
            timings=timings,
        )

    def _classify(self, image, timings: dict) -> Grid:
        start = perf_counter()
        grid = self.extractor.extract(image, self._box)
        squares = batch(grid, mode="rgb")
        ready = perf_counter()
        self._inference = self.engine.classify(squares)
        done = perf_counter()
        self._reasons = uncertain(
            self._inference, squares, self.settings, self.engine.placement
        )
        timings["grid_ms"] = 1000 * (ready - start)
        timings["preprocess_ms"] = self._inference.preprocess_ms
        timings["inference_ms"] = self._inference.inference_ms
        timings["checks_ms"] = 1000 * (perf_counter() - done)
        self._found: Evidence | None = None
        self._crop, self._cells, self._squares = grid.board, grid.squares, squares
        return grid

    def process(self, frame: Frame) -> BoardState | None:
        """None for a frame that is older than what was already processed."""
        if self.engine is None:
            raise ValueError("No recognition backend is loaded")
        if frame.epoch < self.epoch or (
            frame.epoch == self.epoch
            and (frame.id <= self.last_id or frame.time < self.last_time)
        ):
            return None
        if frame.epoch > self.epoch:
            self.reset()
        self.epoch, self.last_id, self.last_time = frame.epoch, frame.id, frame.time
        start, s, image = perf_counter(), self.settings, frame.image
        timings: dict[str, float] = {}
        changed = np.ones(64, bool)
        if self._box is not None:
            x, y, w, h = self._box
            if y + h <= image.shape[0] and x + w <= image.shape[1]:
                part = image[y : y + h, x : x + w]
                changed = (
                    changed_share(self._crop, part, s.pixel_change) > s.share_change
                )
        timings["change_ms"] = 1000 * (perf_counter() - start)
        old = self._box
        ran, spent = self._locate(image, frame.time, float(changed.mean()))
        if ran:
            timings["detection_ms"] = spent
        if self._box is None:
            timings["total_ms"] = 1000 * (perf_counter() - start)
            return self._missing(frame, ran, timings)
        self._seen = True
        moving = self._box != old or bool(changed.any())
        if moving:
            self._classify(image, timings)
            shifted = sum(CROSSING in r for r in self._reasons) >= MISALIGNED
            if (
                shifted
                and self.detect
                and not ran
                and 1000 * (frame.time - self._realigned) >= s.search_ms
            ):
                self._realigned = frame.time
                self.tracker.reset()
                found = self.tracker.update(image)
                ran = True
                if found.detected and found.bounding_box != self._box:
                    self._box = found.bounding_box
                    self._confidence = found.confidence_score
                    self._classify(image, timings)
        self._examine(changed, frame.time, timings)
        state = self._publish(frame, moving, ran, timings)
        timings["total_ms"] = 1000 * (perf_counter() - start)
        return state

    def _examine(self, changed, now: float, timings: dict) -> None:
        """Look for overlays once a doubt lasts. A quiet board costs nothing."""
        if not any(self._reasons):
            self._doubted = None
            self.evidence.reset()
            return
        if self._doubted is None:
            self._doubted = now
        self.evidence.touch(changed)
        self.evidence.compare(self._inference.ids)
        wait = MOVING if changed.any() else EVERY
        if now - self._doubted < PATIENCE or now - self._examined < wait:
            return
        start, self._examined = perf_counter(), now
        if self._found is None:  # A resting picture is examined only once.
            self._found = examine(
                self._inference,
                self._squares,
                self._reasons,
                self.settings,
                self.engine.placement,
            )
        self.evidence.update(self._found, now)
        timings["overlay_ms"] = 1000 * (perf_counter() - start)

    def _publish(self, frame, moving, ran, timings) -> BoardState:
        result: Inference = self._inference
        doubt = any(self._reasons)
        state = self.filter.update(result.ids, doubt, moving, frame.time)
        before = self.history.last
        if state is State.STABLE:
            self.history.confirm(result.ids, frame.time)
        else:
            self.history.expire(frame.time)
        # A new position is compared with the one before it, also once stable.
        base = self.history.previous if state is State.STABLE else self.history.last
        differs = np.zeros(64, bool) if base is None else np.asarray(base) != result.ids
        remarks = warnings(result.ids, base)
        if before is None and state is not State.STABLE:
            differs[:] = False
        found: Evidence | None = self.evidence.last
        if state is State.STABLE:
            found = None
        squares = []
        for i, cell in enumerate(self._cells):
            piece, color = piece_name(int(result.ids[i]))
            second, other = piece_name(int(result.second[i]))
            squares.append(
                SquarePrediction(
                    cell.algebraic,
                    int(result.ids[i]),
                    piece,
                    color,
                    float(result.score[i]),
                    f"{other} {second}" if other else second,
                    float(result.margin[i]),
                    None if result.entropy is None else float(result.entropy[i]),
                    cell.frame_box,
                    self._reasons[i],
                    state is State.STABLE,
                    bool(differs[i]),
                    frame.id,
                    ()
                    if result.top is None
                    else tuple(
                        (CLASSES[int(c)].name.replace("_", " "), float(v))
                        for c, v in zip(result.top[i], result.top_score[i], strict=True)
                    ),
                    (
                        Grade(int(found.grades[i]))
                        if found
                        else Grade.HIDDEN
                        if self._reasons[i]
                        else Grade.CLEAR
                    ).name.lower(),
                )
            )
        return BoardState(
            state,
            frame.id,
            frame.time,
            frame.epoch,
            self.orientation,
            self._box,
            self._confidence,
            result.ids,
            self.filter.candidate,
            self.history.last,
            self.history.time,
            self.history.previous,
            self.history.updates,
            tuple(squares),
            tuple(s.square for s in squares if s.changed),
            float(result.score.min()),
            result.kind,
            tuple(remarks),
            found,
            inferred=moving,
            detected_now=ran,
            timings=timings,
        )


def paused(state: BoardState | None = None) -> BoardState:
    """Nothing is current while capture is off."""
    base = state or BoardState(State.PAUSED)
    return replace(
        base,
        state=State.PAUSED,
        raw=None,
        candidate=None,
        last_stable=None,
        previous_stable=None,
        last_stable_time=None,
        squares=(),
        changed=(),
        evidence=None,
        warnings=(),
        recognition_confidence=None,
    )
