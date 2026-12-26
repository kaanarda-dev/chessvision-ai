"""Revalidate a stable box before attempting local and full-frame recovery."""

from dataclasses import replace
from enum import StrEnum
from time import perf_counter

from chessvision.processing.image_converter import Image, validate

from .board_detector import BoardDetector
from .models import Box, DetectionConfig, DetectionResult


class State(StrEnum):
    SEARCHING = "SEARCHING"
    DETECTED = "DETECTED"
    TRACKING = "TRACKING"
    LOST = "LOST"


class BoardTracker:
    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.detector = BoardDetector(config)
        self.reset()

    def reset(self) -> None:
        self.state = State.SEARCHING
        self.box: Box | None = None
        self.shape: tuple[int, ...] | None = None
        self.misses = 0

    def update(self, frame: Image) -> DetectionResult:
        """Process one scheduled observation. Never return a stale positive."""
        start = perf_counter()
        validate(frame, (3,))
        if self.shape != frame.shape:
            self.reset()
            self.shape = frame.shape
        if self.box:
            result = self.detector.detect(frame, cached=self.box)
            if result.detected:
                self.misses = 0
                self.state = State.TRACKING
                return result
            x, y, w, h = self.box
            pad = max(w, h) // 3
            left, top = max(0, x - pad), max(0, y - pad)
            right, bottom = (
                min(frame.shape[1], x + w + pad),
                min(frame.shape[0], y + h + pad),
            )
            result = self.detector.detect(
                frame, search=(left, top, right - left, bottom - top)
            )
            if not result.detected:
                self.misses += 1
                self.state = State.LOST
                if self.misses >= self.detector.config.max_misses:
                    self.box = None
                    result = self.detector.detect(frame)
        else:
            result = self.detector.detect(frame)
            self.state = State.SEARCHING
        if result.detected:
            self.state = State.DETECTED
            self.box = result.bounding_box
            self.misses = 0
        return replace(result, detection_time_ms=(perf_counter() - start) * 1000)
