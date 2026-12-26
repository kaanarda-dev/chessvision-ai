"""Capture and recognition threads. The window only reads published results."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, RLock, Thread
from time import perf_counter, sleep

from mss.exception import ScreenShotError

from chessvision.capture.monitor_manager import Region
from chessvision.capture.screen_capture import CaptureError, ScreenCapture
from chessvision.detection.models import DetectionConfig

from .board_state import BoardState
from .frame_manager import LatestFrame
from .models import Frame, LiveSettings, State
from .performance import LivePerformance
from .recognizer import Recognizer, paused

log = logging.getLogger("chessvision.live")
CHOICES = (("specialist", "auto"), ("specialist", "cpu"), ("template", "cpu"))


@dataclass(frozen=True, eq=False)
class View:
    """What the window may show. frame is None while nothing was captured."""

    frame: Frame | None
    state: BoardState
    running: bool
    engine: object | None
    loading: str | None
    notice: str | None
    error: str | None


class Controller:
    """Constructed idle. Nothing is captured before start().

    Every change of region, orientation, backend or pause raises the epoch, so
    results that belong to an older setting are thrown away.
    """

    def __init__(
        self,
        load: Callable[[str, str], object],
        source: Callable[[], object] | None = None,
        settings: LiveSettings | None = None,
        detection: DetectionConfig | None = None,
        orientation: str = "white",
        monitor: int = 1,
        listener: Callable[[BoardState], None] | None = None,
    ):
        self.settings = settings or LiveSettings()
        self.monitor, self.region, self.detect = monitor, None, True
        self.orientation = orientation
        self._listener = listener or (lambda state: None)
        self.stats = LivePerformance()
        self._load, self._source = load, source or self._screen
        self._recognizer = Recognizer(None, self.settings, detection, orientation)
        self._lock, self._go, self._stop = RLock(), Event(), Event()
        self._slot = LatestFrame()
        self._engines: dict[tuple[str, str], object] = {}
        self._wanted = self.settings.backend, self.settings.device
        self._engine = None
        self._active: tuple[str, str] | None = None
        self._broken: tuple[str, str] | None = None
        self._loading: str | None = None
        self._notice: str | None = None
        self._error: str | None = None
        self._epoch, self._reset, self._ids = 0, 0, 0
        self._frame: Frame | None = None
        self._state = BoardState(State.PAUSED, orientation=orientation)
        self._threads = [
            Thread(target=self._capture, name="live-capture", daemon=True),
            Thread(target=self._recognize, name="live-recognition", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    # Commands from the window. None of them waits for a thread.

    @property
    def running(self) -> bool:
        return self._go.is_set()

    @property
    def replaced(self) -> int:
        """Pictures that a newer one replaced before recognition."""
        return self._slot.replaced

    @property
    def wanted(self) -> tuple[str, str]:
        return self._wanted

    def _invalidate(self) -> None:
        """Everything read so far belongs to an old setting."""
        with self._lock:
            self._epoch += 1
            self._slot.clear()
            state = State.SEARCHING if self.running else State.PAUSED
            self._state = BoardState(
                state, epoch=self._epoch, orientation=self.orientation
            )
            self._listener(self._state)

    def start(self) -> None:
        """The only way to begin capturing. Called on an explicit key press."""
        with self._lock:
            self._error = self._notice = None
            self.stats.reset()
            self._go.set()
            self._invalidate()

    def pause(self) -> None:
        with self._lock:
            self._go.clear()
            self._epoch += 1
            self._slot.clear()
            self._state = paused(self._state)
            self._listener(self._state)

    def reset(self) -> None:
        self._invalidate()

    def set_region(self, region: Region | None) -> None:
        with self._lock:
            self.region = region
            self._frame = None
            self._invalidate()

    def set_monitor(self, index: int) -> None:
        with self._lock:
            self.monitor, self.region, self._frame = index, None, None
            self._invalidate()

    def set_orientation(self, orientation: str) -> None:
        with self._lock:
            self.orientation = orientation
            self._invalidate()

    def set_detect(self, detect: bool) -> None:
        with self._lock:
            self.detect = detect
            self._invalidate()

    def switch(self) -> tuple[str, str]:
        """Next backend: network on the GPU, network on the CPU, templates."""
        with self._lock:
            now = self._wanted
            if now[0] == "specialist" and now[1] == "cuda":
                now = CHOICES[0]
            index = CHOICES.index(now) if now in CHOICES else len(CHOICES) - 1
            self._wanted = CHOICES[(index + 1) % len(CHOICES)]
            self._invalidate()
            return self._wanted

    def view(self) -> View:
        with self._lock:
            return View(
                self._frame,
                self._state,
                self.running,
                self._engine,
                self._loading,
                self._notice,
                self._error,
            )

    def close(self) -> None:
        self._stop.set()
        self._go.set()  # Wake the capture thread so that it can leave.
        self._slot.close()
        for thread in self._threads:
            thread.join(5)
        self._go.clear()
        for engine in self._engines.values():
            engine.close()
        self._engines.clear()
        self._engine = None

    # Capture thread. It opens, uses and closes the device itself.

    def _screen(self) -> ScreenCapture:
        return ScreenCapture(self.monitor, self.settings.fps, self.region)

    def _capture(self) -> None:
        while not self._stop.is_set():
            self._go.wait()
            if self._stop.is_set():
                return
            source = None
            try:
                with self._lock:
                    epoch, source = self._epoch, self._source()
                source.resume()
                while self.running and not self._stop.is_set():
                    if self._epoch != epoch:
                        break  # A setting changed, open the source again.
                    if (delay := source.delay) > 0:
                        sleep(min(delay, 0.05))
                        continue
                    start = perf_counter()
                    image = source.grab()
                    end = perf_counter()
                    if image is None:
                        with self._lock:
                            self.pause()
                            self._notice = "Recording finished"
                        break
                    with self._lock:
                        if self._epoch != epoch or not self.running:
                            break
                        self._ids += 1
                        self._frame = Frame(image, self._ids, end, epoch)
                        self._slot.put(self._frame)
                    self.stats.tick("capture", end)
                    self.stats.add("capture", 1000 * (end - start))
            except (CaptureError, ScreenShotError, OSError, ValueError) as exc:
                log.error("Capture stopped: %s", exc)
                with self._lock:
                    self.pause()
                    self._frame = None
                    self._error = f"Capture stopped: {exc}"
            finally:
                if source is not None:
                    source.close()

    # Recognition thread. It owns the engines and the recognizer.

    def _prepare(self) -> bool:
        """Load the wanted backend once. Later switches reuse it."""
        wanted = self._wanted
        if wanted not in self._engines:
            with self._lock:
                self._loading = " ".join(wanted)
            try:
                self._engines[wanted] = self._load(*wanted)
            except Exception as exc:  # The window must survive a broken backend.
                log.exception("Cannot load %s", wanted)
                with self._lock:
                    self._error = f"Cannot load {wanted[0]} {wanted[1]}: {exc}"
                    self._loading = None
                    if self._wanted == wanted:
                        self._wanted = self._active or wanted
                        if self._active is None:
                            self._broken = wanted
                return False
        engine = self._engines[wanted]
        with self._lock:
            self._loading = None
            if self._wanted != wanted:
                return False
            if wanted != self._active:
                self._engine, self._active = engine, wanted
                self._error = None
                self._recognizer.set_engine(engine)
                if wanted == CHOICES[0] and engine.device == "cpu":
                    self._notice = "No CUDA. The network runs on the CPU."
        return True

    def _recognize(self) -> None:
        while not self._stop.is_set():
            if self._engine is None or self._wanted != self._active:
                if self._wanted == self._broken:
                    self._stop.wait(0.1)
                    continue
                if not self._prepare():
                    continue
            frame = self._slot.take(0.1)
            if frame is None:
                continue
            recognizer = self._recognizer
            with self._lock:
                orientation, detect = self.orientation, self.detect
            if recognizer.orientation != orientation:
                recognizer.set_orientation(orientation)
            if recognizer.detect != detect:
                recognizer.detect = detect
                recognizer.reset()
            try:
                state = recognizer.process(frame)
            except RuntimeError as exc:
                self._fall_back(exc)
                continue
            if state is not None:
                self._publish(frame, state)

    def _fall_back(self, exc: RuntimeError) -> None:
        """A failing GPU must not end the session silently."""
        log.exception("Recognition failed")
        with self._lock:
            if self._active and str(self._engine.device).startswith("cuda"):
                self._wanted = "specialist", "cpu"
                self._notice = "The GPU failed. Switched to the CPU."
            else:
                self.pause()
                self._error = f"Recognition failed: {exc}"
            self._invalidate()

    def _publish(self, frame: Frame, state: BoardState) -> None:
        now = perf_counter()
        with self._lock:
            if frame.epoch != self._epoch or not self.running:
                return
            fresh = state.confirmed is not None and (
                self._state.stable_updates != state.stable_updates
            )
            self._state = state
            self._listener(state)  # It only appends to a queue.
        self.stats.tick("recognition", now)
        self.stats.add("end_to_end", 1000 * (now - frame.time))
        if state.inferred:
            self.stats.tick("inference", now)
            self.stats.add("active_end_to_end", 1000 * (now - frame.time))
        if state.detected_now:
            self.stats.tick("detection", now)
        if fresh:
            self.stats.tick("stable", now)
        for name, value in state.timings.items():
            self.stats.add(name.removesuffix("_ms"), value)
