"""Capture behavior independent of a physical desktop."""

import mss
import numpy as np
import pytest

from chessvision.capture import screen_capture as module
from chessvision.capture.monitor_manager import Region, list_monitors, select_monitor
from chessvision.capture.screen_capture import CaptureError, ScreenCapture


def test_monitors(desktop):
    monitors = list_monitors()
    assert len(monitors) == 2
    assert monitors[0].primary and not monitors[1].primary
    assert "-1600, -100" in str(monitors[1])
    for invalid in (0, -1, True, 3, 1.0):
        with pytest.raises(ValueError, match="Monitor"):
            select_monitor(monitors, invalid)


def test_mss_buffer_lifetime(desktop, monkeypatch):
    """Use MSS's real NumPy interface on an artificial BGRA buffer."""
    buffer = bytearray([10, 20, 30, 0, 100, 150, 200, 255])
    shot = mss.ScreenShot.from_size(buffer, 2, 1)
    with ScreenCapture(region=Region(0, 0, 2, 1)) as source:
        source.resume()
        source.grab()
        monkeypatch.setattr(desktop[2][-1], "grab", lambda bounds: shot)
        frame = source.grab()
    buffer[:] = bytes(8)
    np.testing.assert_array_equal(frame, [[[10, 20, 30], [100, 150, 200]]])


@pytest.mark.parametrize(
    "rect", [(0, 0, 0, 5), (1, 2, -1, 5), (0.5, 2, 3, 1), (0, 1, 2, True)]
)
def test_invalid_region(rect):
    with pytest.raises(ValueError):
        Region(*rect)


def test_region_and_ownership(desktop):
    _, calls, devices = desktop
    with ScreenCapture(2, region=Region(-1600, -100, 30, 10)) as source:
        with pytest.raises(CaptureError):
            source.grab()
        assert not calls
        source.resume()
        assert not calls
        first = source.grab()
        assert first.shape == (10, 30, 3) and str(first.dtype) == "uint8"
        assert first.flags.owndata and first.flags.c_contiguous
        assert first[0, 0].tolist() == [15, 75, 245]
        assert calls == [dict(left=-1600, top=-100, width=30, height=10)]
        first.fill(0)
        assert source.grab()[0, 0, 0] == 15
        source.pause()
        assert not list(source.frames())
        source.resume()
        source.set_region(None)
        assert source.grab().shape == (900, 1600, 3)
    source.close()
    assert all(d.closed for d in devices)
    with pytest.raises(CaptureError, match="closed"):
        source.resume()


@pytest.mark.parametrize(
    "rect", [(-1, 0, 10, 10), (0, -1, 1, 1), (799, 0, 2, 2), (0, 599, 1, 2)]
)
def test_outside(desktop, rect):
    with pytest.raises(ValueError, match="outside"):
        ScreenCapture(region=Region(*rect))


def test_layout_change(desktop, monkeypatch):
    layout, calls, devices = desktop
    with ScreenCapture(2) as source:
        source.resume()
        source.grab()
        layout.pop()
        monkeypatch.setattr(source, "_refresh", 0)
        with pytest.raises(CaptureError, match="layout changed"):
            source.grab()
        assert source.paused and len(calls) == 1
    assert all(device.closed for device in devices)


def test_device_error(desktop, monkeypatch):
    def fail(*args):
        raise OSError("display disconnected")

    with ScreenCapture() as source:
        source.resume()
        source.grab()
        device = desktop[2][-1]
        monkeypatch.setattr(device, "grab", fail)
        with pytest.raises(CaptureError, match="disconnected"):
            source.grab()
        assert source.paused
    assert device.closed


def test_deadlines(desktop, monkeypatch):
    clock = [5.0]
    monkeypatch.setattr(module, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(module, "sleep", lambda t: clock.__setitem__(0, clock[0] + t))
    with ScreenCapture(target_fps=4, region=Region(0, 0, 1, 1)) as source:
        source.resume()
        assert len(list(source.frames(until=6))) == 4
        assert clock[0] == 6 and source.missed == 0
        clock[0] += 0.51
        source.grab()
        assert source.missed == 2
