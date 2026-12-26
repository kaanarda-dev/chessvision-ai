"""The live window. It opens ready and captures only after a key press."""

import ctypes
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np
from mss.exception import ScreenShotError

from chessvision.capture.monitor_manager import list_monitors
from chessvision.capture.screen_capture import CaptureError, ScreenCapture
from chessvision.core.performance import Performance
from chessvision.dataset.manifest import default_root
from chessvision.processing.image_converter import resize
from chessvision.visualization.render import MINT, banner
from chessvision.visualization.selection import Selection

from .controller import Controller
from .explain import objections
from .models import State
from .view import AMBER, HEIGHT, RED, WIDTH, Options, around, compose, square_under

log = logging.getLogger("chessvision.live")
TITLE = "ChessVision AI — Live Recognition"
EXCLUDE, NORMAL = 0x11, 0x0  # WDA_EXCLUDEFROMCAPTURE, WDA_NONE.
TOGGLES = dict(
    g=("grid", "Grid"),
    k=("coordinates", "Coordinates"),
    l=("labels", "Piece labels"),
    c=("scores", "Scores"),
    x=("changes", "Changed squares"),
    h=("hud", "Diagnostics"),
    b=("board", "Reconstructed board"),
    z=("zoom", "Zoom to the board"),
    v=("clean", "Clean view"),
    p=("inspect", "Square inspection"),
)


def snapshots() -> Path:
    """Local folder outside the repository."""
    return default_root().parent / "live_snapshots"


class LiveApp:
    """One window on the main thread. All slow work happens in the controller."""

    def __init__(
        self,
        controller: Controller,
        folder=None,
        replay=False,
        position=(40, 20),
        tracking=None,
    ):
        self.controller, self.folder = controller, folder or snapshots()
        self.replay, self.position = replay, position
        self.window = f"ChessVision-Live-{os.getpid()}"
        self.options = Options()
        self.tracking, self._told = tracking, 0  # A TrackingPanel or None.
        self.system = Performance()
        self.selection: Selection | None = None
        self.placed = self.canvas = self.hwnd = None
        self.message, self.expiry, self.color = "", 0.0, MINT
        self.leaving = float("-inf")
        self.excluded = False

    def notify(self, text: str, seconds: float = 4, color=MINT) -> None:
        self.message, self.color = text, color
        self.expiry = perf_counter() + seconds

    # Window.

    def _open(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        if sys.platform == "win32":
            user = ctypes.windll.user32
            user.FindWindowW.restype = ctypes.c_void_p
            self.hwnd = user.FindWindowW("Main HighGUI class", self.window)
            if self.hwnd:
                user.SetWindowTextW(ctypes.c_void_p(self.hwnd), TITLE)
        else:
            cv2.setWindowTitle(self.window, TITLE)
        cv2.moveWindow(self.window, *self.position)
        cv2.setMouseCallback(self.window, self._mouse)

    def _exclude(self, active: bool) -> bool:
        """Keep the drawn board of this window out of its own capture."""
        if not self.hwnd or sys.platform != "win32":
            return False
        done = ctypes.windll.user32.SetWindowDisplayAffinity(
            ctypes.c_void_p(self.hwnd), EXCLUDE if active else NORMAL
        )
        self.excluded = bool(done) and active
        return bool(done)

    def _mouse(self, event: int, x: int, y: int, flags: int, data: object) -> None:
        if self.selection is not None:
            self.selection.mouse(event, x, y, flags, data)
            return
        panel = self.tracking
        if panel and event == cv2.EVENT_MOUSEWHEEL:
            panel.wheel(flags < 0)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if panel:
                if text := panel.click(x, y):
                    self.notify(text)
                if panel.page or y < 72:
                    return
            name = square_under(self.controller.view(), self.placed, x, y)
            if name:
                same = self.options.selected == name
                self.options.selected = None if same else name
                self.options.inspect = True

    # Commands.

    def _start(self) -> None:
        hidden = self.replay or self._exclude(True)
        self.controller.start()
        if hidden:
            what = "Playing" if self.replay else "Capture is on"
            self.notify(f"{what}. Press SPACE to pause.")
        else:
            self.notify("Keep this window away from the board.", 8, AMBER)

    def _pause(self) -> None:
        self.controller.pause()
        self._exclude(False)

    def _select(self) -> None:
        """One explicit picture of the monitor, only to draw the region on."""
        if self.replay:
            self.notify("A recording has no screen region.")
            return
        self._pause()
        if self._exclude(True):
            sleep(0.12)  # The desktop needs a moment to redraw without it.
        try:
            with ScreenCapture(self.controller.monitor) as source:
                source.resume()
                frame = source.grab()
                area = source.region
        finally:
            self._exclude(False)
        height = round(WIDTH * frame.shape[0] / frame.shape[1])
        frozen = resize(frame, WIDTH, height, keep_aspect=True)
        banner(frozen, "Drag a box a little larger than the board.  R cancels.")
        self.selection = Selection(frozen, area)

    def _monitor(self) -> None:
        displays = list_monitors()
        if self.replay or not displays:
            self.notify("No other monitor.")
            return
        index = self.controller.monitor % len(displays) + 1
        self.controller.set_monitor(index)
        self.notify(f"Monitor {index} of {len(displays)}, full picture.")

    def _save(self) -> None:
        """Only on request, only to a local folder."""
        view = self.controller.view()
        if view.frame is None or self.canvas is None:
            self.notify("There is no frame to save yet.")
            return
        state = view.state
        folder = self.folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        for name, image in (("window", self.canvas), ("frame", view.frame.image)):
            good, data = cv2.imencode(".png", image)
            if not good:
                raise OSError("Cannot encode the snapshot")
            (folder / f"{name}.png").write_bytes(data.tobytes())
        if state.box is not None and state.epoch == view.frame.epoch:
            self._crops(folder, view.frame.image, state)
        report = dict(
            reasons=objections(state),
            state=state.state.value,
            frame_id=state.frame_id,
            orientation=state.orientation,
            box=state.box,
            detection_confidence=state.detection_confidence,
            warnings=state.warnings,
            timings=state.timings,
            backend=view.engine.name if view.engine else None,
            confirmed=state.confirmed is not None,
            last_stable=None if state.last_stable is None else state.last_stable,
            overlays=state.evidence.overlays if state.evidence else (),
            evidence_steady=bool(state.evidence and state.evidence.steady),
            tracking=self.tracking.diagnosis(state) if self.tracking else None,
            squares=[
                {k: getattr(s, k) for k in s.__dataclass_fields__}
                for s in state.squares
            ],
        )
        text = json.dumps(report, indent=2, default=lambda v: v.tolist())
        (folder / "state.json").write_text(text, encoding="utf-8")
        log.info("Saved a requested snapshot to %s", folder)
        self.notify(f"Diagnosis saved locally: {folder.name}", 6)

    @staticmethod
    def _crops(folder: Path, image, state) -> None:
        """The board with a little room, and every square as it was read."""
        x, y, w, h = around(state.box, image.shape)
        pictures = {"board": image[y : y + h, x : x + w]}
        for s in state.squares:
            u, v, a, b = s.box
            pictures[f"squares/{s.square}"] = image[v : v + b, u : u + a]
        (folder / "squares").mkdir()
        for name, part in pictures.items():
            good, data = cv2.imencode(".png", part)
            if good:
                (folder / f"{name}.png").write_bytes(data.tobytes())

    def key(self, code: int) -> bool:
        """Handle one key. False asks to close the window."""
        key, control = chr(code & 255).lower(), self.controller
        if self.selection is not None:
            if key in ("r", "q", "\x1b"):
                self.selection = None
                self.notify("Selection cancelled. Press SPACE to start.")
            return True
        if self.tracking:
            used, text = self.tracking.key(key)
            if text:
                self.notify(text)
            if used:
                return True
        if key in ("q", "\x1b"):
            if perf_counter() - self.leaving < 2.5:
                return False
            self.leaving = perf_counter()
            self.notify("Press the same key again to close the program.", 2.5, AMBER)
        elif key == " ":
            self._pause() if control.running else self._start()
        elif key == "o":
            other = "black" if control.orientation == "white" else "white"
            control.set_orientation(other)
            self.notify(f"{other.title()} is at the bottom.")
        elif key == "d":
            control.set_detect(not control.detect)
            on = control.detect
            self.notify(
                "Automatic board detection on."
                if on
                else "Detection off. The region itself must be exactly the board."
            )
        elif key == "f":
            control.set_region(None)
            self.notify("The full monitor is used.")
        elif key == "n":
            self._monitor()
        elif key == "t":
            control.reset()
            self.notify("The board is read again. The game is kept.")
        elif key == "m":
            backend, device = control.switch()
            self.notify(f"Backend: {backend}, {device}")
        elif key == "r":
            self._select()
        elif key == "s":
            self._save()
        elif key in TOGGLES:
            name, title = TOGGLES[key]
            value = not getattr(self.options, name)
            setattr(self.options, name, value)
            self.notify(f"{title} {'on' if value else 'off'}", 2)
        return True

    # Loop.

    def _where(self) -> str:
        control = self.controller
        if self.replay:
            return "Source: recording, no screen capture"
        area = control.region
        text = "full monitor" if area is None else f"region {area.width}x{area.height}"
        mode = "" if control.detect else ", detection off"
        return f"Monitor {control.monitor}, {text}{mode}"

    def render(self) -> np.ndarray:
        if self.selection is not None:
            return self.selection.render()
        view, now = self.controller.view(), perf_counter()
        if self.tracking and self.tracking.service.notice[0] != self._told:
            self._told, note, failed = self.tracking.service.notice
            self.notify(note[:150], 6, AMBER if failed else MINT)
        if self.excluded and not view.running:
            self._exclude(False)  # Capture stopped by itself.
        text, color = self.message if now < self.expiry else "", self.color
        if view.error:
            text, color = view.error[:150], RED
        elif not text and view.loading:
            text = f"Loading {view.loading} ..."
        elif not text and view.notice:
            text, color = view.notice, AMBER
        elif not text and view.state.state is State.SEARCHING and view.running:
            text = "No board yet. It must be fully visible, with a little space around."
        if self.tracking and self.tracking.page:
            self.placed = None
            self.canvas = self.tracking.compose(
                view,
                self.controller.orientation,
                self._where(),
                text,
                color,
                self.replay,
            )
            return self.canvas
        stats = self.controller.stats.snapshot()
        self.canvas, self.placed = compose(
            view,
            self.options,
            stats,
            self.system,
            self._where(),
            text,
            color,
            self.replay,
        )
        if self.tracking:
            self.tracking.tabs(self.canvas)
        return self.canvas

    def step(self) -> bool:
        if self.selection is not None and self.selection.result is not None:
            region, self.selection = self.selection.result, None
            self.controller.set_region(region)
            self.notify("Region set. Press SPACE to start.", 8)
        start = perf_counter()
        image = self.render()
        cv2.imshow(self.window, image)
        end = perf_counter()
        self.system.record(start, start, end)
        self.controller.stats.tick("display", end)
        self.controller.stats.add("display", 1000 * (end - start))
        rest = 1 / 30 if self.controller.running else 1 / 20
        code = cv2.waitKey(max(1, int(1000 * (rest - (end - start)))))
        try:
            if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False
        return code == -1 or self.key(code)

    def run(self) -> None:
        try:
            self._open()
            log.info("Live window ready. Capture is off until SPACE.")
            while True:
                try:
                    if not self.step():
                        break
                except (CaptureError, ScreenShotError, OSError, ValueError) as exc:
                    log.error("Live command failed: %s", exc)
                    self.selection = None
                    self.controller.pause()
                    self.notify(str(exc)[:150], 6, RED)
        finally:
            self.controller.close()
            if self.tracking:
                self.tracking.close()
            cv2.destroyAllWindows()


__all__ = ["HEIGHT", "TITLE", "LiveApp", "snapshots"]
