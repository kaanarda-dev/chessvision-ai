"""Separate rates and latencies for every stage of the live pipeline."""

from collections import deque
from threading import Lock
from time import perf_counter

import numpy as np


class Rate:
    """Events per second over a short sliding window."""

    def __init__(self, seconds: float = 2.0):
        self.seconds, self._times = seconds, deque(maxlen=2000)
        self.count = 0

    def tick(self, now: float) -> None:
        self._times.append(now)
        self.count += 1

    def value(self, now: float) -> float:
        recent = [t for t in tuple(self._times) if t > now - self.seconds]
        if len(recent) < 2:
            return 0.0
        return (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6)

    def clear(self) -> None:
        self._times.clear()


class LivePerformance:
    """Shared by the capture, recognition and display threads."""

    RATES = ("capture", "recognition", "inference", "detection", "display", "stable")

    def __init__(self, window: int = 120):
        self._lock = Lock()
        self.window = window
        self.rates = {name: Rate() for name in self.RATES}
        self.latency: dict[str, deque[float]] = {}

    def tick(self, name: str, now: float | None = None) -> None:
        with self._lock:
            self.rates[name].tick(perf_counter() if now is None else now)

    def add(self, name: str, milliseconds: float) -> None:
        with self._lock:
            self.latency.setdefault(name, deque(maxlen=self.window)).append(
                milliseconds
            )

    def reset(self) -> None:
        with self._lock:
            self.latency.clear()
            for rate in self.rates.values():
                rate.clear()

    def snapshot(self, now: float | None = None) -> dict:
        now = perf_counter() if now is None else now
        with self._lock:
            return dict(
                fps={name: rate.value(now) for name, rate in self.rates.items()},
                median_ms={k: float(np.median(v)) for k, v in self.latency.items()},
                p95_ms={
                    k: float(np.percentile(v, 95)) for k, v in self.latency.items()
                },
            )
