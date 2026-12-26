"""The real worker and renderer, driven with synthetic frames only."""

from concurrent.futures import Future

import cv2
import numpy as np

from chessvision.detection.board_tracker import State
from chessvision.detection.models import DetectionConfig
from chessvision.detection.synthetic import Scene, render_scene
from chessvision.visualization.board_overlay import BoardOverlay
from chessvision.visualization.preview import Preview


def test_live_controls_and_original_crop(desktop, settings):
    view = Preview(settings)
    scene = Scene(pieces=26, highlights=3)
    frame = render_scene(scene)
    original = frame.copy()
    try:
        view.frame = frame
        view.key(ord("k"))
        assert "No verified" in view.message
        assert not view.boards.enabled and not desktop[1]
        for key in "dvb":
            view.key(ord(key))
        view.boards.submit(frame)
        job = view.boards.pending
        view.boards.submit(frame)
        assert view.boards.pending is job
        job.result(timeout=5)
        assert view.boards.poll()
        assert view.boards.state == State.DETECTED
        preview = view._render(False)
        assert preview.shape[1] > 810
        view.key(ord("g"))
        view.key(ord("k"))
        view.key(ord("k"))
        files = list((settings.directory / "boards").glob("board_*.png"))
        assert len(files) == 2
        saved = cv2.imdecode(np.frombuffer(files[0].read_bytes(), np.uint8), 1)
        np.testing.assert_array_equal(saved, original[60:572, 100:612])
        np.testing.assert_array_equal(frame, original)
        assert view.boards.board(np.zeros_like(frame)) is None
        view.boards.due = 0
        view.boards.submit(frame)
        view.boards.pending.result(timeout=5)
        assert view.boards.poll() and view.boards.state == State.TRACKING
        assert view.boards.fps > 0
        view.key(ord("t"))
        assert view.boards.result is None
        view.key(ord("d"))
        assert not view.boards.enabled
    finally:
        view.boards.close()
        view.source.close()


def test_superseded_result_and_error():
    overlay = BoardOverlay(DetectionConfig(enabled=True))
    try:
        frame = render_scene(Scene(kind="blank"))
        overlay.submit(frame)
        overlay.reset()
        overlay.pending.result(timeout=5)
        assert not overlay.poll() and overlay.result is None
        overlay.submit(frame)
        overlay.pending.result(timeout=5)
        assert overlay.poll()
        assert not overlay.result.detected
        overlay.debug = True
        overlay.draw(frame.copy(), frame, True)
        overlay.pending = Future()
        overlay.pending.set_exception(RuntimeError("worker error"))
        assert overlay.poll() and not overlay.enabled
    finally:
        overlay.close()
