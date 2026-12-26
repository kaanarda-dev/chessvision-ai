"""Exercise the GUI state machine and render arrays without real windows."""

import cv2
import numpy as np
import pytest

from chessvision import cli
from chessvision.capture.monitor_manager import Region
from chessvision.visualization import preview
from chessvision.visualization.preview import Preview
from chessvision.visualization.selection import Selection


def test_ready_no_grabs(desktop, settings, monkeypatch):
    view = Preview(settings)
    monkeypatch.setattr(view, "_open", lambda: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    keys = iter(map(ord, "hgs+-q"))
    monkeypatch.setattr(cv2, "waitKey", lambda t: next(keys))
    view.run()
    assert not desktop[1] and not settings.directory.exists()
    assert not view.hud and view.gray


def test_preview_preserves_original(desktop, settings, monkeypatch):
    view = Preview(settings)
    view.key(32)
    display = view._render(True)
    assert display.shape == (540, 720, 3)
    view.key(ord("g"))
    view.key(32)
    assert view.source.paused
    gray = view._render(False)
    assert len(set(gray[300, 300])) == 1
    view.key(ord("s"))
    saved = next(settings.directory.glob("*.png"))
    restored = cv2.imdecode(np.frombuffer(saved.read_bytes(), np.uint8), 1)
    np.testing.assert_array_equal(restored, view.frame)
    assert (restored == [15, 75, 245]).all()

    def fail(*args):
        raise PermissionError()

    monkeypatch.setattr(preview, "save_png", fail)
    view.key(ord("s"))
    assert "failed" in view.message
    view.key(ord("m"))
    assert view.source.monitor.index == 2 and view.frame is None
    view.key(32)
    view._render(True)
    view.key(ord("r"))
    assert view.selection is not None
    frozen = view._render(False)
    assert (frozen == [15, 75, 245]).all()
    view._mouse(cv2.EVENT_LBUTTONDOWN, 0, 0, 0, None)
    view._mouse(cv2.EVENT_LBUTTONUP, 479, 269, 0, None)
    assert view.selection.result == Region(-1600, -100, 800, 450)
    view._region(view.selection.result)
    view.key(ord("r"))
    view.key(ord("f"))
    assert view.source.region == view.source.monitor.bounds
    assert not view.key(27)
    view.source.close()


def test_reverse_selection():
    frame = np.zeros((50, 100, 3), np.uint8)
    sel = Selection(frame, Region(-500, -40, 400, 200))
    sel.mouse(cv2.EVENT_LBUTTONDOWN, 120, 60, 0, None)
    sel.mouse(cv2.EVENT_MOUSEMOVE, 25, 10, 0, None)
    assert sel.render().any() and not frame.any()
    sel.mouse(cv2.EVENT_LBUTTONUP, 25, 10, 0, None)
    assert sel.result == Region(-400, 0, 300, 160)


def test_selection_and_change_in_event_loop(desktop, settings, monkeypatch):
    layout, calls, devices = desktop
    view = Preview(settings)
    monkeypatch.setattr(view, "_open", lambda: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    def events():
        yield 32
        yield ord("r")
        view._mouse(cv2.EVENT_LBUTTONDOWN, 0, 0, 0, None)
        view._mouse(cv2.EVENT_LBUTTONUP, 359, 269, 0, None)
        yield -1
        assert calls[-1]["width"] == 400
        yield 32
        layout.pop()
        layout[1]["width"] = 1024
        yield 32
        assert view.display_error and view.source.paused
        yield 32
        yield ord("m")
        assert view.source.region.width == 1024 and view.source.paused
        yield ord("m")
        yield ord("q")

    keys = events()
    monkeypatch.setattr(cv2, "waitKey", lambda t: next(keys))
    view.run()
    assert len(calls) == 2
    assert all(d.closed for d in devices)


def test_cli(desktop, settings, monkeypatch, capsys):
    monkeypatch.setattr(cli, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "configure_logging", lambda *args: None)
    assert cli.main(["--list-monitors"]) == 0
    assert "Monitor 2" in capsys.readouterr().out
    opts = ["--config", str(settings.root / "config.yaml")]
    assert cli.main([*opts, "--monitor", "0"]) == 1
    windows = []
    monkeypatch.setattr(Preview, "run", lambda view: windows.append(view))
    assert (
        cli.main([*opts, "--monitor", "2", "--fps", "25", "--grayscale", "--no-hud"])
        == 0
    )
    assert windows[0].gray and not windows[0].hud
    assert windows[0].source.monitor.index == 2
    assert windows[0].source.period == pytest.approx(0.04)
    assert not desktop[1]
    assert cli.main([*opts, "--benchmark", "1", "--fps", "5"]) == 0
    assert '"average_fps"' in capsys.readouterr().out
    assert desktop[1]
