"""Manual integration gate. This test captures real pixels in memory."""

import os

import pytest

from chessvision.capture.monitor_manager import enable_dpi_awareness
from chessvision.capture.screen_capture import ScreenCapture


@pytest.mark.desktop
@pytest.mark.skipif(
    os.getenv("CHESSVISION_ALLOW_CAPTURE") != "1",
    reason="Real screen capture requires explicit opt-in",
)
def test_real_screen():
    enable_dpi_awareness()
    with ScreenCapture() as source:
        source.resume()
        frame = source.grab()
        assert frame.shape == (source.region.height, source.region.width, 3)
        assert str(frame.dtype) == "uint8"
