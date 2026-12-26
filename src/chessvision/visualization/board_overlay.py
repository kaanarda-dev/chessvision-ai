"""One in-flight detection, independent presentation and manual board export."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np

from chessvision.detection.board_tracker import BoardTracker, State
from chessvision.detection.candidate_generator import edge_map
from chessvision.detection.models import (
    Box,
    DetectionConfig,
    DetectionResult,
    scale_box,
)
from chessvision.processing.image_converter import Image, crop, resize

from .render import INK, MINT, WHITE, label

log = logging.getLogger(__name__)


class BoardOverlay:
    """Only the worker updates the tracker. GUI polls immutable results."""

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        self.enabled = config.enabled
        self.debug = config.debug
        self.isolated = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board")
        self.pending: Future[DetectionResult] | None = None
        self.owner: BoardTracker | None = None
        self.reset()

    def reset(self) -> None:
        # Discard obsolete results by tracker identity, never queue behind them.
        self.tracker = BoardTracker(self.config)
        self.result: DetectionResult | None = None
        self.state = State.SEARCHING
        self.fps = self.last = self.due = 0.0

    def close(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)

    def poll(self) -> bool:
        if self.pending is None or not self.pending.done():
            return False
        job, self.pending = self.pending, None
        if self.owner is not self.tracker:
            return False
        try:
            self.result = job.result()
        except (ValueError, cv2.error, RuntimeError) as exc:
            log.error("Board detector stopped: %s", exc)
            self.enabled = False
            self.reset()
            return True
        self.state = self.tracker.state
        now = perf_counter()
        self.fps = 1 / (now - self.last) if self.last and now > self.last else 0.0
        self.last = now
        delay = (
            self.config.validation_ms if self.tracker.box else self.config.interval_ms
        )
        self.due = now + delay / 1000
        return True

    def submit(self, frame: Image) -> None:
        """Skip busy intervals. Only the current owned BGR frame is submitted."""
        now = perf_counter()
        if self.enabled and self.pending is None and now >= self.due:
            self.owner = self.tracker
            self.pending = self.worker.submit(self.tracker.update, frame)
        if self.result and now > self.due + max(
            0.5, 2 * self.config.validation_ms / 1000
        ):
            self.result = None
            self.state = State.LOST

    def verify(self, frame: Image) -> DetectionResult | None:
        """Gate asynchronous geometry against the actual current pixels."""
        result = self.result
        if self.enabled and result and result.bounding_box:
            if self.tracker.shape == frame.shape:
                current = self.tracker.detector.detect(
                    frame, cached=result.bounding_box
                )
                if current.detected:
                    return current
            self.state = State.LOST
            self.result = None
            self.due = 0
        return None

    def board(self, frame: Image) -> Image | None:
        """Recheck the current original frame synchronously before a manual save."""
        current = self.verify(frame)
        if current and current.bounding_box:
            return crop(frame, *current.bounding_box)
        return None

    def draw(self, display: Image, frame: Image, show_hud: bool) -> Image:
        if not self.enabled:
            return display
        r = self.result
        if self.debug:
            display[edge_map(display) > 26] = (220, 159, 66)
        h, w = display.shape[:2]

        def project(bounds: Box) -> Box:
            return scale_box(bounds, (frame.shape[1], frame.shape[0]), (w, h))

        if r and self.debug:
            for candidate in r.candidates:
                x, y, bw, bh = project(candidate.box)
                color = (65, 65, 228) if candidate.reason else (10, 180, 244)
                cv2.rectangle(display, (x, y), (x + bw - 1, y + bh - 1), color, 1)
        if r and r.bounding_box:
            x, y, bw, bh = project(r.bounding_box)
            if self.debug:
                for k in range(1, 8):
                    a, b = x + round(k * bw / 8), y + round(k * bh / 8)
                    cv2.line(display, (a, y), (a, y + bh - 1), MINT, 1)
                    cv2.line(display, (x, b), (x + bw - 1, b), MINT, 1)
            cv2.rectangle(display, (x, y), (x + bw - 1, y + bh - 1), (48, 240, 65), 2)
        if show_hud or self.debug:
            lines = [f"{self.state.value}    {self.fps:.1f} detection FPS"]
            if r:
                lines += [
                    f"{r.detection_method}   {r.detection_time_ms:.1f} ms"
                    f"   {r.candidate_count} candidates",
                    f"{r.width}x{r.height}   cell {r.estimated_square_size:.1f}"
                    f"   score {r.confidence_score:.3f}",
                ]
                if self.debug:
                    lines.append("edges > geometry > grid > color")
                    lines.extend(
                        f"{k}: {v:.2f}" for k, v in r.diagnostic_scores.items()
                    )
                    lines.append(r.rejection_reason or "accepted")
            scale = min(1.0, w / 745, h / 350)
            start = w - int(362 * scale)
            cv2.rectangle(
                display, (start, 0), (w, int((12 + 22 * len(lines)) * scale)), INK, -1
            )
            for i, line in enumerate(lines):
                label(
                    display,
                    line,
                    start + 6,
                    int((20 + 22 * i) * scale),
                    0.46 * scale,
                    WHITE if i else MINT,
                )
        if self.isolated and r and r.bounding_box:
            x, y, bw, bh = r.bounding_box
            side = min(h, max(1, w // 2))
            board = resize(frame[y : y + bh, x : x + bw], side, side, keep_aspect=True)
            panel = np.full((h, side + 12, 3), INK, np.uint8)
            top = (h - len(board)) // 2
            panel[top : top + len(board), 6 : 6 + board.shape[1]] = board
            return np.concatenate((display, panel), axis=1)
        return display
