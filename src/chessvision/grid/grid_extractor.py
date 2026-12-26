"""Exact proportional geometry, cached separately from immutable frame data."""

from functools import lru_cache
from time import perf_counter
from uuid import uuid4

from chessvision.processing.image_converter import Image, validate

from .coordinate_mapper import algebraic
from .models import Box, Geometry, Grid, GridConfig, Square


def boundaries(length: int) -> tuple[int, ...]:
    """Nine edges, nearest integer with ties to even, including 0 and length."""
    if type(length) is not int or length < 8:
        raise ValueError("Each board axis must contain at least eight pixels")
    return tuple(round(i * length / 8) for i in range(9))


def compute_geometry(box: Box) -> Geometry:
    """Construct all half-open board-relative cells from a frame-relative box."""
    x, y, w, h = box
    if type(x) is not int or type(y) is not int or min(x, y) < 0:
        raise ValueError("Board origin must be nonnegative frame pixels")
    xs, ys = boundaries(w), boundaries(h)
    cells = tuple(
        (xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])
        for r in range(8)
        for c in range(8)
    )
    return Geometry(box, xs, ys, cells)


geometry = lru_cache(maxsize=32, typed=True)(compute_geometry)


class GridExtractor:
    """Pass a frame and detector box, or omit the box for a pre-cropped board."""

    def __init__(self, config: GridConfig | None = None) -> None:
        self.config = config or GridConfig()

    def extract(
        self,
        frame: Image,
        box: Box | None = None,
        *,
        frame_id: str | None = None,
        screen_origin: tuple[int, int] | None = None,
        confidence: float | None = None,
    ) -> Grid:
        start = perf_counter()
        validate(frame, (3,))
        if box is None:
            box = (0, 0, frame.shape[1], frame.shape[0])
        if (
            not isinstance(box, tuple)
            or len(box) != 4
            or any(type(v) is not int for v in box)
        ):
            raise ValueError("Expected an integer (x,y,width,height) box")
        x, y, w, h = box
        if x + w > frame.shape[1] or y + h > frame.shape[0]:
            raise ValueError("Board outside source frame")
        if screen_origin is not None and (
            not isinstance(screen_origin, tuple)
            or len(screen_origin) != 2
            or any(type(v) is not int for v in screen_origin)
        ):
            raise ValueError("Invalid screen origin")
        if confidence is not None and (
            type(confidence) not in (int, float) or not 0 <= confidence <= 1
        ):
            raise ValueError("Confidence must be in [0,1]")
        if frame_id is not None and (not isinstance(frame_id, str) or not frame_id):
            raise ValueError("Expected a nonempty frame identifier")
        g = geometry(box)
        if 2 * self.config.inner_margin >= min(w, h) // 8:
            raise ValueError("Inner margin would erase part or all of a square")
        board = frame[y : y + h, x : x + w].copy()
        board.flags.writeable = False
        frame_id = frame_id or uuid4().hex
        squares = []
        for index, cell in enumerate(g.cells):
            a, b, cw, ch = cell
            row, col = divmod(index, 8)
            absolute = (x + a, y + b, cw, ch)
            screen = (
                None
                if screen_origin is None
                else (screen_origin[0] + x + a, screen_origin[1] + y + b, cw, ch)
            )
            squares.append(
                Square(
                    row,
                    col,
                    index,
                    algebraic(row, col, self.config.orientation),
                    cell,
                    absolute,
                    screen,
                    self.config.orientation,
                    frame_id,
                    board[b : b + ch, a : a + cw],
                    self.config,
                )
            )
        return Grid(
            g,
            board,
            tuple(squares),
            self.config,
            frame_id,
            screen_origin,
            confidence,
            (perf_counter() - start) * 1000,
        )
