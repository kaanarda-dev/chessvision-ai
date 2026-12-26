"""Deterministic clocks, no desktop and no real benchmark."""

import pytest

from chessvision.capture import screen_capture
from chessvision.capture.monitor_manager import Region
from chessvision.capture.screen_capture import ScreenCapture
from chessvision.core import performance
from chessvision.core.performance import Performance, benchmark


def test_rollover():
    stats = Performance(2)
    for start in (1, 1.5, 1.75, 1.875):
        stats.record(start, start + 0.002, start + 0.005, 3)
    assert stats.fps == 8
    assert stats.average_fps == pytest.approx(2 / 0.375)
    assert stats.capture_ms == pytest.approx(2)
    assert stats.processing_ms == pytest.approx(3)
    assert stats.total_ms == pytest.approx(5)
    assert stats.frames == 4 and stats.missed == 3
    assert stats.peak_mib >= stats.memory_mib > 0
    stats.reset_interval()
    stats.record(100, 100, 100)
    assert stats.fps == stats.average_fps == 0
    with pytest.raises(ValueError):
        stats.record(100, 100, 100)
    with pytest.raises(ValueError):
        stats.record(103, 102, 104)


def test_benchmark(desktop, monkeypatch):
    clock = [0.0]

    def advance(t):
        clock[0] += t

    for module in (screen_capture, performance):
        monkeypatch.setattr(module, "perf_counter", lambda: clock[0])
        monkeypatch.setattr(module, "sleep", advance)
    with ScreenCapture(target_fps=4, region=Region(0, 0, 4, 4)) as source:
        grab = source.grab
        times = iter([0.002, 0.004, 0.006, 0.008])

        def timed_grab():
            frame = grab()
            advance(next(times))
            return frame

        monkeypatch.setattr(source, "grab", timed_grab)
        result = benchmark(source, 1)
        assert result.frames == result.average_fps == 4
        assert result.min_fps == result.max_fps == 4
        assert result.average_latency_ms == pytest.approx(5)
        assert result.p95_latency_ms == pytest.approx(7.7)
        assert result.peak_rss_mib > 0 and result.missed == 0
        assert source.paused
        with pytest.raises(ValueError):
            benchmark(source, 0)
