"""Exercise hover, inspection, export and async invalidation without a display."""

from dataclasses import replace

import cv2
import numpy as np

from chessvision.detection.synthetic import Scene, render_scene
from chessvision.visualization import preview
from chessvision.visualization.grid_view import INSPECTOR, SHEET
from chessvision.visualization.preview import Preview


def finish(view):
    view.boards.pending.result(timeout=5)
    assert view.boards.poll()
    return view._render(False)


def test_controls(desktop, settings, monkeypatch):
    view = Preview(settings)
    try:
        view.key(ord("e"))
        assert "No verified" in view.message
        scene = Scene(pieces=15, highlights=2)
        original = render_scene(scene)
        view.frame = original.copy()
        view.key(ord("i"))
        assert view.boards.enabled and view.cells.enabled
        display = finish(view)
        assert display.shape[0] > 540
        grid = view.cells.grid
        assert grid.frame_id == view.frame_id
        assert grid.screen_origin == (0, 0) and len(grid.squares) == 64
        xs, ys = view.cells.mapper.preview_edges()
        view._mouse(cv2.EVENT_MOUSEMOVE, xs[1] + 2, ys[2] + 3, 0, None)
        assert view.cells.hover == 17
        view._render(False)
        assert "statistics" in vars(grid.squares[17])
        assert "statistics" not in vars(grid.squares[5])
        view._mouse(cv2.EVENT_LBUTTONDOWN, xs[2] + 1, ys[3] + 1, 0, None)
        assert view.cells.selected == 26 and view.cells.show_inspector
        view.key(ord("j"))
        view.key(ord("c"))
        view.key(ord("o"))
        view._render(False)
        assert view.cells.grid.squares[0].algebraic == "h1"
        assert view.cells.grid.frame_id == grid.frame_id
        np.testing.assert_array_equal(original, view.frame)
        windows = {}
        monkeypatch.setattr(cv2, "imshow", lambda k, v: windows.update({k: v}))
        monkeypatch.setattr(cv2, "destroyWindow", lambda k: windows.pop(k))
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
        view.cells.windows(True)
        assert windows[INSPECTOR].shape == (420, 720, 3)
        assert windows[SHEET].shape == (738, 680, 3)
        view.key(ord("p"))
        view.cells.windows(True)
        assert INSPECTOR not in windows
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 0)
        view.cells.windows(True)
        assert not view.cells.show_sheet
        view.key(ord("e"))
        folder = next((settings.root / "data" / "exports").iterdir())
        top = cv2.imdecode(
            np.frombuffer((folder / "squares" / "h1.png").read_bytes(), np.uint8),
            cv2.IMREAD_COLOR,
        )
        np.testing.assert_array_equal(top, original[60:124, 100:164])

        def failure(*args):
            raise OSError("disk full")

        monkeypatch.setattr(preview, "export_grid", failure)
        view.key(ord("e"))
        assert "failed" in view.message
        view.key(ord("i"))
        view._render(False)
        assert not view.cells.mouse(cv2.EVENT_MOUSEMOVE, 0, 0)
        assert not desktop[1]
    finally:
        view.boards.close()
        view.source.close()


def test_stale_detection_and_recovery(desktop, settings):
    view = Preview(settings)
    try:
        scene = Scene(size=320)
        view.frame = render_scene(scene)
        view.key(ord("i"))
        view.frame = render_scene(replace(scene, position=(525, 280)))
        finish(view)
        assert view.cells.grid is None and view.boards.result is None
        view.boards.reset()
        view.boards.submit(view.frame)
        finish(view)
        old = view.cells.grid
        assert old.geometry.box == (525, 280, 320, 320)
        view.frame = render_scene(replace(scene, position=(525, 280), pieces=32))
        view._render(False)
        assert old.frame_id != view.cells.grid.frame_id
        assert not np.array_equal(old.board, view.cells.grid.board)
        view.frame = render_scene(replace(scene, size=464))
        view._render(False)
        assert view.cells.grid is None
        view.boards.reset()
        view.boards.submit(view.frame)
        finish(view)
        assert view.cells.grid.geometry.box == (100, 60, 464, 464)
        view.frame = np.zeros((400, 400, 3), np.uint8)
        view._render(False)
        assert view.cells.grid is None and view.boards.result is None
        view.key(ord("e"))
        assert not (settings.root / "data" / "exports").exists()
        view.key(ord("p"))
        assert view.cells.selected == 0
        view.key(ord("f"))
        assert view.cells.mapper is None
    finally:
        view.boards.close()
        view.source.close()
