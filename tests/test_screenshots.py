"""PNG files use only synthetic data in pytest temporary directories."""

from datetime import datetime
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from chessvision.processing import screenshots


def test_exclusive_and_lossless(tmp_path, monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2026, 12, 24, 15, 30, 45, 123456)
    monkeypatch.setattr(screenshots, "datetime", clock)
    frame = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    dest = tmp_path / "örnek"
    first = screenshots.save_png(frame, dest)
    second = screenshots.save_png(255 - frame, dest)
    assert first.name == "capture_20261224_153045_123456.png"
    assert second != first
    for file, expected in [(first, frame), (second, 255 - frame)]:
        restored = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), 1)
        np.testing.assert_array_equal(restored, expected)


def test_encode_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    with pytest.raises(OSError):
        screenshots.save_png(np.zeros((2, 2, 3), np.uint8), tmp_path)
    assert not list(tmp_path.iterdir())
