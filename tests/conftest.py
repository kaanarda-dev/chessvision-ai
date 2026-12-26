"""Reusable synthetic desktops. Real capture is always opt-in."""

from pathlib import Path

import mss
import numpy as np
import pytest

from chessvision.core.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes(CONFIG.read_bytes())
    return load_config(path)


class FakeDevice:
    def __init__(self, monitors, calls):
        self.monitors = monitors
        self.calls = calls
        self.closed = False

    def grab(self, bounds):
        assert not self.closed
        self.calls.append(bounds)
        a = np.empty((bounds["height"], bounds["width"], 4), np.uint8)
        a[:] = (15, 75, 245, 0)
        return a

    def close(self):
        assert not self.closed
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@pytest.fixture
def desktop(monkeypatch):
    layout = [
        {},
        dict(left=0, top=0, width=800, height=600, is_primary=True),
        dict(left=-1600, top=-100, width=1600, height=900),
    ]
    calls, devices = [], []

    def factory():
        device = FakeDevice(layout, calls)
        devices.append(device)
        return device

    monkeypatch.setattr(mss, "MSS", factory)
    return layout, calls, devices
