"""Interactive grid rendered only on preview buffers and auxiliary windows."""

from dataclasses import replace

import cv2
import numpy as np

from chessvision.grid import Grid, GridConfig, GridExtractor, Orientation, Square
from chessvision.grid.coordinate_mapper import CoordinateMapper
from chessvision.grid.models import Box
from chessvision.grid.square_processor import process
from chessvision.processing.image_converter import Image

from .render import INK, MINT, MUTED, PANEL, WHITE, label

GOLD = (69, 192, 255)
INSPECTOR = "ChessVision | Square inspector"
SHEET = "ChessVision | All 64 squares"


def inspector(square: Square) -> Image:
    """Three representations of one square from the very same snapshot."""
    card = np.full((420, 720, 3), INK, np.uint8)
    label(card, square.algebraic, 28, 51, 1.14, MINT, 2)
    label(
        card,
        f"ROW {square.row}    COL {square.column}     "
        f"{square.width} x {square.height} px",
        130,
        46,
        0.60,
        WHITE,
    )
    standardized = process(square.image, square.config, mode="bgr")
    gray = process(square.image, square.config, mode="gray")
    size = square.config.size
    for i, (name, img) in enumerate(
        (
            ("ORIGINAL", square.image),
            (f"STANDARD   {size} x {size}", standardized),
            ("GRAYSCALE", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)),
        )
    ):
        x = 28 + 228 * i
        card[75:283, x : x + 208] = cv2.resize(
            img, (208, 208), interpolation=cv2.INTER_NEAREST
        )
        label(card, name, x, 309, 0.5, MUTED)
    stats = square.statistics
    b, g, r = stats["mean_bgr"]
    label(
        card,
        f"Frame box   {square.frame_box}    |    {square.orientation.name}",
        28,
        357,
        0.55,
        WHITE,
    )
    label(
        card,
        f"BGR  {b:.1f}  {g:.1f}  {r:.1f}     "
        f"Gray  {stats['mean_gray']:.1f}     SD  {stats['std_gray']:.1f}",
        28,
        392,
        0.55,
        MINT,
    )
    return card


def contact_sheet(grid: Grid) -> Image:
    """Display isolated originals in visual order with external captions."""
    sheet = np.full((738, 680, 3), INK, np.uint8)
    label(sheet, "SQUARES   /   64", 18, 34, 0.64, MINT, 2)
    label(sheet, grid.config.orientation.name, 485, 34, 0.56, MUTED)
    for s in grid.squares:
        x, y = 16 + s.column * 82, 54 + s.row * 85
        sheet[y : y + 64, x : x + 64] = cv2.resize(
            s.image, (64, 64), interpolation=cv2.INTER_LINEAR
        )
        label(sheet, s.algebraic, x + 22, y + 79, 0.43, WHITE)
    return sheet


class GridView:
    """Bind a snapshot to frame identity, not just unchanging screen geometry."""

    def __init__(self, config: GridConfig) -> None:
        self.config = config
        self.enabled = config.enabled
        self.labels = config.labels
        self.show_inspector = self.show_sheet = False
        self.opened: set[str] = set()
        self.selected: int | None = None
        self.clear()

    @property
    def active(self) -> bool:
        return self.enabled or self.show_inspector or self.show_sheet

    def clear(self) -> None:
        self.grid: Grid | None = None
        self.mapper: CoordinateMapper | None = None
        self.hover: int | None = None

    def toggle(self, key: str) -> str:
        if key == "o":
            side = (
                Orientation.BLACK_BOTTOM
                if self.config.orientation == Orientation.WHITE_BOTTOM
                else Orientation.WHITE_BOTTOM
            )
            self.config = replace(self.config, orientation=side)
            self.clear()
            return side.name
        if key == "i":
            self.enabled = not self.enabled
            self.mapper = None
            self.hover = None
            return "Grid on" if self.enabled else "Grid off"
        if key == "c":
            self.labels = not self.labels
            return "Coordinates on" if self.labels else "Coordinates off"
        if key == "p":
            self.show_inspector = not self.show_inspector
            if self.selected is None:
                self.selected = self.hover if self.hover is not None else 0
            return "Inspector on" if self.show_inspector else "Inspector off"
        self.show_sheet = not self.show_sheet
        return "Contact sheet on" if self.show_sheet else "Contact sheet off"

    def update(
        self,
        frame: Image,
        frame_id: str,
        box: Box,
        origin: tuple[int, int],
        confidence: float,
    ) -> Grid:
        if (
            self.grid is None
            or self.grid.frame_id != frame_id
            or self.grid.geometry.box != box
            or self.grid.screen_origin != origin
        ):
            self.grid = GridExtractor(self.config).extract(
                frame,
                box,
                frame_id=frame_id,
                screen_origin=origin,
                confidence=confidence,
            )
        return self.grid

    def mouse(self, event: int, x: int, y: int) -> bool:
        if not self.mapper or not self.enabled:
            return False
        previous = self.hover
        self.hover = self.mapper.hit(x, y)
        if event == cv2.EVENT_LBUTTONDOWN and self.hover is not None:
            self.selected = self.hover
            self.show_inspector = True
            return True
        return previous != self.hover

    def draw(
        self, image: Image, frame_size: tuple[int, int], width: int | None = None
    ) -> Image:
        grid = self.grid
        if not self.enabled or grid is None:
            return image
        h, w = image.shape[:2]
        w = width or w
        self.mapper = CoordinateMapper(
            grid.geometry, frame_size, (w, h), grid.screen_origin or (0, 0)
        )
        xs, ys = self.mapper.preview_edges()
        right, bottom = min(w - 1, xs[-1]), min(h - 1, ys[-1])
        for x, y in zip(xs, ys, strict=True):
            x, y = min(w - 1, x), min(h - 1, y)
            cv2.line(image, (x, ys[0]), (x, bottom), MINT, 1)
            cv2.line(image, (xs[0], y), (right, y), MINT, 1)
        for s in grid.squares:
            x, y = xs[s.column], ys[s.row]
            x2, y2 = xs[s.column + 1], ys[s.row + 1]
            if self.labels and min(x2 - x, y2 - y) >= 20:
                cv2.rectangle(image, (x + 1, y + 1), (x + 19, y + 16), INK, -1)
                label(image, s.algebraic, x + 2, y + 13, 0.41, WHITE)
            if s.index in (self.selected, self.hover):
                color = GOLD if s.index == self.selected else WHITE
                cv2.rectangle(image, (x, y), (x2 - 1, y2 - 1), color, 2)
        info = f"{grid.config.orientation.name}    Grid {grid.extraction_ms:.2f} ms"
        index = self.hover if self.hover is not None else self.selected
        if index is not None:
            s = grid.squares[index]
            stats = s.statistics
            b, g, r = stats["mean_bgr"]
            info += (
                f"   {s.algebraic}   {s.width}x{s.height}   BGR {b:.0f}/{g:.0f}/{r:.0f}"
                f"   Gray {stats['mean_gray']:.1f}   SD {stats['std_gray']:.1f}"
            )
        else:
            info += "    Hover for values   /   Click to inspect"
        view = cv2.copyMakeBorder(image, 0, 38, 0, 0, cv2.BORDER_CONSTANT, value=PANEL)
        label(view, info, 9, h + 25, min(0.52, w / 1750), WHITE)
        return view

    def windows(self, visible: bool) -> None:
        """Call on the UI thread. Close stale views on board loss or selection."""
        for name, field in ((INSPECTOR, "show_inspector"), (SHEET, "show_sheet")):
            if name in self.opened:
                try:
                    present = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    present = False
                if not present:
                    setattr(self, field, False)
                    self.opened.discard(name)
            if visible and self.grid and getattr(self, field):
                card = (
                    contact_sheet(self.grid)
                    if name == SHEET
                    else inspector(self.grid.squares[self.selected or 0])
                )
                cv2.imshow(name, card)
                self.opened.add(name)
            elif name in self.opened:
                cv2.destroyWindow(name)
                self.opened.discard(name)
