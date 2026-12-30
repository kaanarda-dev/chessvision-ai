"""Single screenshots after a key press. There is no capture loop here."""

from pathlib import Path

import numpy as np

from chessvision.capture.monitor_manager import Region, list_monitors, select_monitor
from chessvision.capture.screen_capture import ScreenCapture
from chessvision.dataset import manifest as io


class Desktop:
    def __init__(self, monitor: int, memory: Path | None = None):
        self.monitor = select_monitor(list_monitors(), monitor)
        self.memory = memory
        self.region: Region | None = None
        if memory and memory.is_file():
            region = Region(**io.read(memory))
            if self.monitor.bounds.contains(region):
                self.region = region

    def _grab(self, region: Region | None) -> np.ndarray:
        with ScreenCapture(self.monitor.index, region=region) as device:
            device.resume()
            return device.grab()

    def whole(self) -> np.ndarray:
        """One frozen picture of the monitor, used only to draw the region."""
        return self._grab(None)

    def choose(self, region: Region) -> None:
        if not self.monitor.bounds.contains(region):
            raise ValueError("Region outside the monitor")
        self.region = region
        if self.memory:
            io.write(
                self.memory,
                {k: getattr(region, k) for k in ("left", "top", "width", "height")},
            )

    def take(self) -> np.ndarray:
        if self.region is None:
            raise ValueError("Choose a region with R first")
        return self._grab(self.region)

    def covered(self, window: tuple[int, int, int, int]) -> bool:
        """Whether the Studio window lies over the chosen region."""
        r, (x, y, w, h) = self.region, window
        return (
            r is not None
            and x < r.left + r.width
            and r.left < x + w
            and y < r.top + r.height
            and r.top < y + h
        )
