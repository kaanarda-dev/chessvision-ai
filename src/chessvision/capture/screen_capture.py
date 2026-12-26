"""Single-threaded acquisition with explicit start and no frame queue."""

from collections.abc import Iterator
from dataclasses import asdict
from time import perf_counter, sleep
from typing import Self

import mss
import numpy as np
from mss.exception import ScreenShotError

from chessvision.core.config import integer
from chessvision.processing.image_converter import Image, bgra_to_bgr

from .monitor_manager import Region, list_monitors, select_monitor


class CaptureError(RuntimeError):
    """Acquisition stopped. Recheck the display before resuming."""


class ScreenCapture:
    """Construct paused. Resume explicitly, then grab once or iterate frames.

    Each frame is an independent, writable contiguous H x W x 3 BGR uint8
    array. All operations should run on the thread that opens the device.
    """

    def __init__(
        self, monitor: int = 1, target_fps: int = 30, region: Region | None = None
    ) -> None:
        self.monitor = select_monitor(list_monitors(), monitor)
        self.period = 1 / integer(target_fps, "target_fps", 1000)
        self._device: mss.MSS | None = None
        self._closed = False
        self.paused = True
        self.missed = 0
        self._next = self._refresh = 0.0
        self.set_region(region)

    def set_region(self, region: Region | None) -> None:
        """Select absolute desktop bounds or reset to the full monitor."""
        if region is not None and (
            not isinstance(region, Region) or not self.monitor.bounds.contains(region)
        ):
            raise ValueError(f"Region outside {self.monitor}")
        self.region = region or self.monitor.bounds
        self._next = 0.0

    def _check_layout(self) -> None:
        monitors = list_monitors()
        if self.monitor not in monitors:
            self.pause()
            raise CaptureError("Display layout changed. Check monitor selection.")
        self._refresh = perf_counter() + 1

    def resume(self) -> None:
        """Start a new timing interval, leaving the first grab to the caller."""
        if self._closed:
            raise CaptureError("Capture is closed")
        if self.paused:
            self._check_layout()
            self._next = 0.0
            self.paused = False

    def pause(self) -> None:
        self.paused = True

    @property
    def delay(self) -> float:
        """Seconds before the next frame is due, for GUI event scheduling."""
        return max(0.0, self._next - perf_counter())

    def grab(self) -> Image:
        """Immediately acquire a single frame, bypassing the iterator's wait."""
        if self.paused:
            raise CaptureError("Resume capture before grabbing a frame")
        try:
            start = perf_counter()
            if start >= self._refresh:
                self._check_layout()
            if self._device is None:
                self._device = mss.MSS()
            raw = self._device.grab(asdict(self.region))
            frame = bgra_to_bgr(np.asarray(raw))
        except (OSError, ScreenShotError, ValueError) as exc:
            self.pause()
            raise CaptureError(f"Could not capture monitor: {exc}") from exc
        if self._next and start >= self._next:
            skipped = int((start - self._next) / self.period)
            self.missed += skipped
            self._next += (skipped + 1) * self.period
        else:
            self._next = start + self.period
        return frame

    def frames(self, *, until: float | None = None) -> Iterator[Image]:
        """Pace continuous capture until paused, closed or a perf_counter deadline."""
        while not self.paused:
            remaining = float("inf") if until is None else until - perf_counter()
            if remaining <= 0:
                break
            delay = min(remaining, self.delay)
            if delay > 0:
                sleep(delay)
                continue
            yield self.grab()

    def close(self) -> None:
        """Release the device exactly once."""
        self.pause()
        self._closed = True
        if self._device is not None:
            self._device.close()
            self._device = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
