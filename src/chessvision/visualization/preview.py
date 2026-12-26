"""Event-driven OpenCV monitor. No screen grab occurs before Space."""

import ctypes
import logging
import os
import sys
from time import perf_counter
from uuid import uuid4

import cv2
from mss.exception import ScreenShotError

from chessvision.capture.monitor_manager import Region, list_monitors
from chessvision.capture.screen_capture import CaptureError, ScreenCapture
from chessvision.core.config import Config
from chessvision.core.performance import Performance
from chessvision.grid import Grid
from chessvision.grid.exporter import export_grid
from chessvision.processing.image_converter import Image
from chessvision.processing.screenshots import save_png

from .board_overlay import BoardOverlay
from .grid_view import GridView
from .render import banner, draw_hud, prepare, ready
from .selection import Selection

log = logging.getLogger(__name__)


class Preview:
    """Manage ready, live, frozen selection and paused states on one thread."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.boards = BoardOverlay(config.detection)
        self.cells = GridView(config.grid)
        self.boards.enabled |= self.cells.enabled
        self.title = f"{config.name} — Vision Monitor"
        self.window = (
            f"ChessVision-{os.getpid()}" if sys.platform == "win32" else self.title
        )
        self.source = ScreenCapture(config.monitor, config.target_fps, config.region)
        self.stats = Performance(config.rolling_window)
        self.frame = None
        self.selection: Selection | None = None
        self.gray, self.hud = config.grayscale, config.show_hud
        self.width, self.height = config.width, config.height
        self.message = ""
        self.display_error = False
        self.expiry = 0.0
        self.dirty = True

    @property
    def frame(self) -> Image | None:
        return self._frame

    @frame.setter
    def frame(self, value: Image | None) -> None:
        self._frame = value
        self.frame_id = uuid4().hex if value is not None else ""
        if value is None:
            self.cells.clear()

    def _open(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        if sys.platform == "win32":
            # The Win32 HighGUI backend can interpret UTF-8 titles as ANSI.
            user = ctypes.windll.user32
            user.FindWindowW.restype = ctypes.c_void_p
            hwnd = user.FindWindowW("Main HighGUI class", self.window)
            if hwnd:
                user.SetWindowTextW(ctypes.c_void_p(hwnd), self.title)
            else:
                cv2.setWindowTitle(self.window, self.title)
        cv2.setMouseCallback(self.window, self._mouse)

    def _mouse(self, event: int, x: int, y: int, flags: int, data: object) -> None:
        if self.selection is not None:
            self.selection.mouse(event, x, y, flags, data)
            self.dirty = True
        elif self.cells.mouse(event, x, y):
            self.dirty = True

    def _notify(self, text: str) -> None:
        self.message = text
        self.expiry = perf_counter() + 3
        self.dirty = True

    def _switch(self) -> None:
        monitors = list_monitors()
        if not monitors:
            raise CaptureError("No monitors available")
        index = self.source.monitor.index % len(monitors) + 1
        if (
            len(monitors) == 1
            and monitors[0] == self.source.monitor
            and not self.display_error
        ):
            self._notify("Only one monitor detected")
            return
        replacement = ScreenCapture(index, self.config.target_fps)
        self.source.close()
        self.source = replacement
        self.boards.reset()
        self.display_error = False
        self.frame = None
        self.stats = Performance(self.config.rolling_window)
        self._notify(f"Monitor {index} selected. Press SPACE to start.")

    def _region(self, area: Region | None) -> None:
        self.source.set_region(area)
        self.boards.reset()
        self.frame = None
        self.stats.reset_interval()
        self.dirty = True

    def _stop_on_error(self, exc: Exception) -> None:
        """Keep the controls usable and never silently switch capture sources."""
        self.source.pause()
        self.display_error = True
        self.boards.reset()
        self.frame = None
        self.selection = None
        log.error("Capture stopped: %s", exc)
        self._notify("Display unavailable. Check monitors, then press M or restart.")

    def _save(self, *, board: bool = False) -> None:
        if self.frame is None:
            self._notify("No frame available")
            return
        try:
            if board:
                original = self.boards.board(self.frame)
                if original is None:
                    self._notify("No verified board in current frame")
                    return
                path = save_png(original, self.config.directory / "boards", board=True)
            else:
                path = save_png(self.frame, self.config.directory)
        except (OSError, cv2.error) as exc:
            log.error("PNG save failed: %s", exc)
            self._notify("Save failed. Check directory and permissions.")
        else:
            log.info("Saved %s", path)
            self._notify(f"Saved {path.name}")

    def _snapshot(self) -> Grid | None:
        result = self.boards.verify(self.frame) if self.frame is not None else None
        if not result or not result.bounding_box:
            self.cells.clear()
            return None
        region = self.source.region
        return self.cells.update(
            self.frame,
            self.frame_id,
            result.bounding_box,
            (region.left, region.top),
            result.confidence_score,
        )

    def _export(self) -> None:
        try:
            grid = self._snapshot()
            if grid is None:
                self._notify("No verified grid in current frame")
                return
            folder = export_grid(grid, self.config.root / self.cells.config.directory)
            log.info("Exported grid %s", folder)
            self._notify("Exported 64 squares: " + folder.name)
        except (OSError, ValueError, cv2.error) as exc:
            log.error("Grid export failed: %s", exc)
            self._notify("Grid export failed. See log.")

    def key(self, code: int) -> bool:
        """Handle one key. Return false to request shutdown."""
        key = chr(code & 255).lower()
        if key in ("q", "\x1b"):
            return False
        self.dirty = True
        if key == "s":
            self._save()
            return True
        if self.selection is not None:
            if key == "r":
                self.selection = None
                self.source.set_region(self.source.region)
                self.stats.reset_interval()
            return True
        if key in "iocpj":
            self._notify(self.cells.toggle(key))
            if key in "ipj" and self.cells.active and not self.boards.enabled:
                self.boards.enabled = True
                self.boards.reset()
            if self.frame is not None and self.source.paused and self.cells.active:
                self.boards.submit(self.frame)
        elif key == "e":
            self._export()
        elif key == "d":
            self.boards.enabled = not self.boards.enabled
            self.boards.reset()
            self.cells.clear()
            self._notify("Detection on" if self.boards.enabled else "Detection off")
        elif key == "v":
            self.boards.debug = not self.boards.debug
            self._notify("Diagnostics on" if self.boards.debug else "Diagnostics off")
        elif key == "b":
            self.boards.isolated = not self.boards.isolated
            self._notify("Board view on" if self.boards.isolated else "Board view off")
        elif key == "t":
            self.boards.reset()
            self.cells.clear()
            self._notify("Tracking reset")
        elif key == "k":
            self._save(board=True)
        elif key == " ":
            if self.display_error:
                self._notify("Check displays and press M to refresh before starting.")
            elif self.source.paused:
                self.source.resume()
                self.boards.reset()
                self.message = ""
                self.stats.reset_interval()
                log.info(
                    "Started %s, region=%s", self.source.monitor, self.source.region
                )
            else:
                self.source.pause()
                log.info("Paused")
        elif key == "g":
            self.gray = not self.gray
        elif key == "h":
            self.hud = not self.hud
        elif key == "m":
            self._switch()
        elif key == "f":
            self._region(None)
        elif key == "r" and self.frame is not None:
            frozen = prepare(self.frame, self.width, self.height, False)
            self.selection = Selection(frozen, self.source.region)
            self.message = ""
            log.info("Drag to select a region or press R to cancel")
        elif key in ("+", "=", "-"):
            factor = 0.8 if key == "-" else 1.25
            self.width = max(1, min(8192, round(self.width * factor)))
            self.height = max(1, min(8192, round(self.height * factor)))
        return True

    def _render(self, due: bool) -> Image:
        source = self.source
        if self.selection is not None:
            return self.selection.render()
        if due:
            start = perf_counter()
            self.frame = source.grab()
            captured = perf_counter()
        if self.frame is None:
            display = ready(
                self.width,
                self.height,
                source.monitor.index,
                source.region,
                self.config.target_fps,
                self.gray,
                self.hud,
                self.boards.enabled,
                self.cells.enabled,
                self.cells.config.orientation.value,
            )
        else:
            display = prepare(self.frame, self.width, self.height, self.gray)
            if due:
                self.stats.record(start, captured, perf_counter(), source.missed)
                self.boards.submit(self.frame)
            width = display.shape[1]
            if self.cells.active:
                try:
                    self._snapshot()
                except ValueError as exc:
                    self.cells.clear()
                    self._notify(str(exc))
            else:
                self.cells.clear()
                if self.boards.result and self.boards.result.detected:
                    self.boards.verify(self.frame)
            display = self.boards.draw(display, self.frame, self.hud)
            if self.hud:
                draw_hud(
                    display[:, :width],
                    self.stats,
                    source.monitor.index,
                    source.region,
                    self.gray,
                )
            display = self.cells.draw(display, self.frame.shape[1::-1], width)
            if (
                self.cells.enabled
                and self.cells.grid
                and (self.message or source.paused)
            ):
                display = cv2.copyMakeBorder(display, 0, 36, 0, 0, cv2.BORDER_CONSTANT)
            if source.paused:
                banner(display, "PAUSED    /    SPACE to resume")
        if self.message:
            banner(display, self.message)
        return display

    def _step(self) -> bool:
        """Present one update and process input, including while paused."""
        if self.selection and self.selection.result:
            self._region(self.selection.result)
            self.selection = None
        if self.message and perf_counter() >= self.expiry:
            self.message = ""
            self.dirty = True
        active = self.selection is None and not self.source.paused
        if self.boards.poll():
            self.dirty = True
        due = active and not self.source.delay
        if due or self.dirty:
            cv2.imshow(self.window, self._render(due))
            self.cells.windows(self.selection is None)
            self.dirty = False
        delay = min(16, int(self.source.delay * 1000)) if active else 16
        code = cv2.waitKey(max(1, delay))
        try:
            if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            # HighGUI can remove the native window before the close event returns.
            return False
        return code == -1 or self.key(code)

    def run(self) -> None:
        """Pump events between deadlines even with a very low FPS setting."""
        try:
            self._open()
            log.info("Ready. Press SPACE to start capture, Q to exit.")
            while True:
                try:
                    if not self._step():
                        break
                except (CaptureError, ScreenShotError) as exc:
                    self._stop_on_error(exc)
        finally:
            self.boards.close()
            self.source.close()
            cv2.destroyAllWindows()
