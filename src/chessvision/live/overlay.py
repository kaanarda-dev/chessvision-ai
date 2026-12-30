"""Small foreign shapes on the board, such as result badges and cursors.

One doubtful square keeps a whole board unconfirmed. That is right for a held
piece, but a badge stays for as long as the position does. This module repeats
the same checks, with the same limits, on a copy without the foreign shape. It
never edits a reading and never makes a board STABLE. The result is only
evidence, which the tracker may compare with legal moves.
"""

from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from .confidence import INSET, LOW, crossing
from .models import Inference, LiveSettings
from .placement import SHIFTS, TONE, Placement

SIDE = 64
LARGEST = 0.62  # Of a square. Pieces of the theme are larger, badges smaller.
SMALLEST = 30  # Pixels of 4096. Less is noise at an outline.
FULLNESS = 0.40  # Share of its frame that a compact shape fills.
SLACK = 3  # Pixels around a known outline that still belong to the piece.
ALIGNED = 0.005  # Median missing share of a box without a visible error.
GONE = 0.06  # A resting piece misses hardly any part of its outline.


class Grade(IntEnum):
    """How far a square can be used as evidence."""

    CLEAR = 0  # No objection.
    PARTLY = 1  # An overlay was found, everything around it passes the checks.
    HIDDEN = 2  # The doubt has no harmless explanation.


@dataclass(frozen=True, eq=False)
class Evidence:
    """A reading with doubts, square by square. steady is set by the filter."""

    ids: np.ndarray  # The unchanged reading.
    grades: np.ndarray
    overlays: tuple[tuple[float, float, float, float], ...]  # x, y, w, h in squares
    marked: np.ndarray  # Squares touched by an overlay.
    steady: bool = False

    @property
    def hidden(self) -> int:
        return int((self.grades == Grade.HIDDEN).sum())


def _join(squares: np.ndarray) -> np.ndarray:
    """64 squares in visual order to one picture, without seams."""
    s = squares.shape[1]
    grid = squares.reshape(8, 8, s, s, *squares.shape[3:]).swapaxes(1, 2)
    return grid.reshape(8 * s, 8 * s, *squares.shape[3:])


def _split(board: np.ndarray) -> np.ndarray:
    grid = board.reshape(8, SIDE, 8, SIDE, *board.shape[2:]).swapaxes(1, 2)
    return grid.reshape(64, SIDE, SIDE, *board.shape[2:])


def _grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    kernel = np.ones((2 * pixels + 1,) * 2, np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _foreground(squares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Everything unlike the square's own color. Coordinates are left out."""
    a, b = INSET, SIDE - 1 - INSET
    line = slice(a, b + 1)
    ring = np.concatenate(
        [
            squares[:, a, line],
            squares[:, b, line],
            squares[:, line, a],
            squares[:, line, b],
        ],
        axis=1,
    )
    background = np.median(ring, axis=1).round().astype(np.uint8)
    flat = np.broadcast_to(background[:, None, None], squares.shape)
    parts = cv2.split(cv2.absdiff(_join(squares), _join(flat)))
    mask = _split(cv2.max(cv2.max(parts[0], parts[1]), parts[2]) > TONE)
    mask = mask.copy()
    mask[::8, :16, :12] = False  # Rank numbers of the left column.
    mask[56:, 50:, 50:] = False  # File letters of the bottom row.
    return mask, background


def _outlines(masks, ids, placement: Placement) -> tuple[np.ndarray, np.ndarray]:
    """Best known outline per square and the share of it that is not there."""
    shapes = placement.shapes.reshape(-1, SIDE, SIDE) > 0
    known, best = np.zeros_like(masks), np.zeros(64)
    occupied = [i for i in np.flatnonzero(ids) if (placement.labels == ids[i]).any()]
    if not occupied:
        return known, best
    # All pieces share the small error of the box, so one shift serves the board.
    wrong = np.asarray(ids)[occupied][:, None] != placement.labels

    def missing(shifts) -> np.ndarray:
        flat = np.stack([np.roll(masks[occupied], shift, (1, 2)) for shift in shifts])
        flat = flat.reshape(len(shifts) * len(occupied), -1).astype(np.float32)
        lost = 1 - (flat @ placement.shapes.T) / placement.area
        lost = lost.reshape(len(shifts), len(occupied), -1)
        lost[:, wrong] = np.inf
        return lost

    shifts = ((0, 0),)
    lost = missing(shifts)
    if np.median(lost[0].min(1)) > ALIGNED:
        shifts = (*shifts, *SHIFTS)
        lost = missing(shifts)
    gone = lost.min(2)
    middle = np.median(gone, axis=1)
    size = np.array([abs(dy) + abs(dx) for dy, dx in shifts])
    chosen = int(np.lexsort((size, middle.round(3)))[0])
    dy, dx = shifts[chosen]
    for n, i in enumerate(occupied):
        known[i] = np.roll(shapes[lost[chosen, n].argmin()], (-dy, -dx), (0, 1))
        best[i] = gone[chosen, n]
    return known, best


def _shapes(extra: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Compact small components of the whole board picture."""
    board = cv2.morphologyEx(
        _join(extra).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(board, connectivity=8)
    keep, boxes = np.zeros(board.shape, bool), []
    for n in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[n])
        if (
            area >= SMALLEST
            and max(w, h) <= LARGEST * SIDE
            and area >= FULLNESS * w * h
        ):
            keep |= labels == n
            boxes.append((x, y, w, h))
    return keep, boxes


def examine(
    result: Inference,
    squares: np.ndarray,
    reasons: tuple[tuple[str, ...], ...],
    settings: LiveSettings,
    placement: Placement | None,
) -> Evidence:
    """Grade every square of a doubtful reading."""
    grades = np.array([Grade.HIDDEN if r else Grade.CLEAR for r in reasons])
    nothing = np.zeros(64, bool)
    if placement is None or not placement.labels.size:
        return Evidence(result.ids, grades, (), nothing)
    masks, background = _foreground(squares)
    known, gone = _outlines(masks, result.ids, placement)
    spare = _split(_grow_each(known))
    found, boxes = _shapes(masks & ~spare)
    if not boxes:
        return Evidence(result.ids, grades, (), nothing)
    cover = _split(_grow(found, 2)) & ~known
    marked = cover.any((1, 2))
    copy = squares.copy()
    for i in np.flatnonzero(marked):
        copy[i][cover[i]] = background[i]
    crossed = crossing(copy) > settings.edge_share
    off = np.zeros(64, bool)
    if settings.min_overlap:
        limit = settings.min_overlap
        off = placement.overlap(copy, result.ids, limit) < limit
    for i in np.flatnonzero(marked):
        doubts = reasons[i]
        if doubts and LOW not in doubts:
            if not crossed[i] and not off[i] and gone[i] <= GONE:
                grades[i] = Grade.PARTLY
    unit = 1 / SIDE
    return Evidence(
        result.ids,
        grades,
        tuple(tuple(round(v * unit, 3) for v in box) for box in boxes),
        marked,
    )


def _grow_each(known: np.ndarray) -> np.ndarray:
    """Known outlines with a little room, as one picture."""
    return _grow(_join(known), SLACK)
