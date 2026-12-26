"""Validate pixel partition and snapshot integrity independently of detection."""

import numpy as np

from chessvision.processing.image_converter import Image, validate

from .coordinate_mapper import algebraic
from .grid_extractor import compute_geometry
from .models import Grid


def reconstruct(grid: Grid) -> Image:
    """Reconstruct without resizing or blending, rejecting gaps and overlaps."""
    validate(grid.board, (3,))
    g = grid.geometry
    x, y, w, h = g.box
    if g != compute_geometry(g.box) or grid.board.shape[:2] != (h, w):
        raise ValueError("Inconsistent boundaries or board shape")
    if len(grid.squares) != 64:
        raise ValueError("Expected exactly 64 squares")
    rebuilt = np.empty_like(grid.board)
    for index, (cell, s) in enumerate(zip(g.cells, grid.squares, strict=True)):
        r, c = divmod(index, 8)
        a, b, cw, ch = cell
        expected = (x + a, y + b, cw, ch)
        origin = grid.screen_origin
        screen = (x + a + origin[0], y + b + origin[1], cw, ch) if origin else None
        if (
            s.board_box != cell
            or s.frame_box != expected
            or s.screen_box != screen
            or s.image.shape != (ch, cw, 3)
            or s.image.dtype != np.uint8
        ):
            raise ValueError(f"Gap, overlap or invalid dimensions at square {index}")
        if (
            s.row != r
            or s.column != c
            or s.index != index
            or s.frame_id != grid.frame_id
            or s.orientation != grid.config.orientation
            or s.algebraic != algebraic(r, c, grid.config.orientation)
        ):
            raise ValueError(f"Invalid coordinate or frame at square {index}")
        rebuilt[b : b + ch, a : a + cw] = s.image
    return rebuilt


def validate_grid(grid: Grid) -> None:
    """Raise on any invalid geometry, mapping or changed pixel."""
    if not np.array_equal(reconstruct(grid), grid.board):
        raise ValueError("Board reconstruction differs from source")
