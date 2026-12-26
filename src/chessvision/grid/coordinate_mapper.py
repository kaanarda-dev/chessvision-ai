"""Visual rows start at the top. Coordinates refer to pixel edges."""

from bisect import bisect_right
from dataclasses import dataclass

from .models import Geometry, Orientation, Point


def algebraic(row: int, column: int, orientation: Orientation) -> str:
    if any(type(i) is not int or not 0 <= i < 8 for i in (row, column)):
        raise ValueError("Expected row and column in 0..7")
    if Orientation(orientation) == Orientation.BLACK_BOTTOM:
        row, column = 7 - row, 7 - column
    return chr(97 + column) + str(8 - row)


def indices(name: str, orientation: Orientation) -> tuple[int, int]:
    if (
        not isinstance(name, str)
        or len(name) != 2
        or name[0] not in "abcdefgh"
        or name[1] not in "12345678"
    ):
        raise ValueError("Invalid chess coordinate")
    row, col = 8 - int(name[1]), ord(name[0]) - 97
    if Orientation(orientation) == Orientation.BLACK_BOTTOM:
        return 7 - row, 7 - col
    return row, col


@dataclass(frozen=True)
class CoordinateMapper:
    """Translate continuous points without early rounding.

    capture_origin is the screen position of the source region, frame_offset
    is the location of a subframe within it. Preview excludes side panels.
    """

    geometry: Geometry
    frame_size: tuple[int, int]
    preview_size: tuple[int, int]
    capture_origin: tuple[int, int] = (0, 0)
    frame_offset: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        if min(*self.frame_size, *self.preview_size) <= 0:
            raise ValueError("Frame and preview dimensions must be positive")

    def frame_to_capture(self, p: Point) -> Point:
        return p[0] + self.frame_offset[0], p[1] + self.frame_offset[1]

    def capture_to_frame(self, p: Point) -> Point:
        return p[0] - self.frame_offset[0], p[1] - self.frame_offset[1]

    def frame_to_screen(self, p: Point) -> Point:
        x, y = self.frame_to_capture(p)
        return x + self.capture_origin[0], y + self.capture_origin[1]

    def screen_to_frame(self, p: Point) -> Point:
        return self.capture_to_frame(
            (p[0] - self.capture_origin[0], p[1] - self.capture_origin[1])
        )

    def board_to_frame(self, p: Point) -> Point:
        return p[0] + self.geometry.box[0], p[1] + self.geometry.box[1]

    def frame_to_board(self, p: Point) -> Point:
        return p[0] - self.geometry.box[0], p[1] - self.geometry.box[1]

    def frame_to_preview(self, p: Point) -> Point:
        return (
            p[0] * self.preview_size[0] / self.frame_size[0],
            p[1] * self.preview_size[1] / self.frame_size[1],
        )

    def preview_to_frame(self, p: Point) -> Point:
        return (
            p[0] * self.frame_size[0] / self.preview_size[0],
            p[1] * self.frame_size[1] / self.preview_size[1],
        )

    def preview_edges(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        g = self.geometry
        return (
            tuple(
                round(self.frame_to_preview(self.board_to_frame((x, 0)))[0])
                for x in g.xs
            ),
            tuple(
                round(self.frame_to_preview(self.board_to_frame((0, y)))[1])
                for y in g.ys
            ),
        )

    def hit(self, x: int, y: int) -> int | None:
        """Use the same rounded boundaries as the overlay, excluding right/bottom."""
        xs, ys = self.preview_edges()
        col, row = bisect_right(xs, x) - 1, bisect_right(ys, y) - 1
        if 0 <= row < 8 and 0 <= col < 8:
            return row * 8 + col
        return None
