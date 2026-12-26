"""Map a mouse drag over a frozen preview to desktop pixel bounds."""

from dataclasses import dataclass
from math import ceil

import cv2

from chessvision.capture.monitor_manager import Region
from chessvision.processing.image_converter import Image

from .render import MINT


@dataclass
class Selection:
    frozen: Image
    area: Region
    anchor: tuple[int, int] | None = None
    cursor: tuple[int, int] | None = None
    result: Region | None = None

    def mouse(self, event: int, x: int, y: int, flags: int, data: object) -> None:
        """Include both endpoint pixels and support reverse drags."""
        h, w = self.frozen.shape[:2]
        point = max(0, min(w - 1, x)), max(0, min(h - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            self.anchor = self.cursor = point
        elif self.anchor is not None:
            self.cursor = point
            if event == cv2.EVENT_LBUTTONUP:
                x0, x1 = sorted((self.anchor[0], point[0]))
                y0, y1 = sorted((self.anchor[1], point[1]))
                if x0 == x1 or y0 == y1:
                    self.anchor = self.cursor = None
                    return
                area = self.area
                left, top = x0 * area.width // w, y0 * area.height // h
                right = ceil((x1 + 1) * area.width / w)
                bottom = ceil((y1 + 1) * area.height / h)
                self.result = Region(
                    area.left + left, area.top + top, right - left, bottom - top
                )

    def render(self) -> Image:
        """Never paint onto the frozen image or original frame."""
        if self.anchor is None or self.cursor is None:
            return self.frozen
        display = self.frozen.copy()
        cv2.rectangle(display, self.anchor, self.cursor, MINT, 2)
        return display
