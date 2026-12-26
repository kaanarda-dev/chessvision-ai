"""Rolling intervals for live display and numerical capture benchmark results."""

from array import array
from collections import deque
from dataclasses import dataclass
from time import perf_counter, sleep

import numpy as np
import psutil

from chessvision.capture.screen_capture import ScreenCapture

from .config import integer


class Performance:
    """FPS uses start-to-start intervals. Latencies exclude intentional waiting."""

    def __init__(self, window: int = 60) -> None:
        self._intervals: deque[float] = deque(maxlen=integer(window, "window"))
        self._process = psutil.Process()
        self._sample_time = self._last_start = None
        self.fps = self.capture_ms = self.processing_ms = self.total_ms = 0.0
        self.cpu = self.memory_mib = self.peak_mib = 0.0
        self.frames = self.missed = 0
        psutil.cpu_percent()

    @property
    def average_fps(self) -> float:
        return len(self._intervals) / sum(self._intervals) if self._intervals else 0.0

    def reset_interval(self) -> None:
        """Exclude time spent paused or choosing a region."""
        self._intervals.clear()
        self._last_start = None
        self.fps = 0.0

    def record(
        self, start: float, captured: float, processed: float, missed: int = 0
    ) -> None:
        """Record monotonic timestamps and cumulative missed deadlines."""
        if not start <= captured <= processed:
            raise ValueError("Out-of-order frame timing")
        if self._last_start is not None:
            delta = start - self._last_start
            if delta <= 0:
                raise ValueError("Frame times must increase")
            self._intervals.append(delta)
            self.fps = 1 / delta
        self._last_start = start
        self.capture_ms = (captured - start) * 1000
        self.processing_ms = (processed - captured) * 1000
        self.total_ms = (processed - start) * 1000
        self.frames += 1
        self.missed = missed
        if self._sample_time is None or processed - self._sample_time >= 0.5:
            self.cpu = psutil.cpu_percent()
            self.memory_mib = self._process.memory_info().rss / 2**20
            self.peak_mib = max(self.peak_mib, self.memory_mib)
            self._sample_time = processed


@dataclass(frozen=True)
class BenchmarkResult:
    seconds: float
    frames: int
    missed: int
    average_fps: float
    min_fps: float | None
    max_fps: float | None
    average_latency_ms: float
    p95_latency_ms: float
    peak_rss_mib: float


def benchmark(source: ScreenCapture, seconds: int, window: int = 60) -> BenchmarkResult:
    """Run an explicitly requested headless benchmark, retaining only numbers."""
    integer(seconds, "benchmark seconds", 3600)
    stats = Performance(window)
    latencies = array("d")
    slowest, fastest = float("inf"), 0.0
    source.resume()
    begin = perf_counter()
    end = begin + seconds
    try:
        while (now := perf_counter()) < end:
            if delay := source.delay:
                sleep(min(delay, end - now))
                continue
            start = perf_counter()
            frame = source.grab()
            captured = perf_counter()
            stats.record(start, captured, captured, source.missed)
            del frame
            latencies.append(stats.capture_ms)
            if stats.fps:
                slowest = min(slowest, stats.fps)
                fastest = max(fastest, stats.fps)
    finally:
        source.pause()
    elapsed = perf_counter() - begin
    if not latencies:
        raise RuntimeError("No frames captured")
    return BenchmarkResult(
        elapsed,
        stats.frames,
        stats.missed,
        stats.frames / elapsed,
        slowest if stats.frames > 1 else None,
        fastest or None,
        float(np.mean(latencies)),
        float(np.percentile(latencies, 95)),
        stats.peak_mib,
    )
