"""Which squares cannot be trusted, and visual oddities worth reporting.

Nothing here changes a prediction. Chess rules are not used to repair a board.
"""

import numpy as np

from chessvision.dataset.classes import CLASSES

from .models import Inference, LiveSettings

LOW, CROSSING, DISPLACED = "low_confidence", "crossing", "displaced"
INSET = 2  # Of 64 pixels. Tolerates a small box error.
TONE = 40.0  # Largest channel difference from the background, 0..255.


def crossing(squares: np.ndarray) -> np.ndarray:
    """Largest share of one side that differs from the square's background.

    A resting piece of the fixed theme keeps clear of its square's edge. A piece
    held between squares does not, whatever the classifier says about it.
    """
    x = squares.astype(np.float32)
    a, b = INSET, 63 - INSET
    sides = np.stack(
        [
            x[:, a, a : b + 1],
            x[:, b, a : b + 1],
            x[:, a : b + 1, a],
            x[:, a : b + 1, b],
        ],
        axis=1,
    )
    background = np.median(sides.reshape(len(x), -1, 3), axis=1)[:, None, None]
    return (np.abs(sides - background).max(-1) > TONE).mean(-1).max(-1)


def uncertain(
    result: Inference, squares: np.ndarray, settings: LiveSettings, placement=None
) -> tuple[tuple[str, ...], ...]:
    """Reasons per square. An empty tuple means no visible objection.

    placement is an optional Placement with the resting outlines of the theme.
    """
    limit = (
        settings.min_confidence if result.kind == "softmax" else settings.min_separation
    )
    low = result.score < limit
    across = crossing(squares) > settings.edge_share
    off = np.zeros(64, bool)
    if placement is not None and settings.min_overlap:
        limit = settings.min_overlap
        off = placement.overlap(squares, result.ids, limit) < limit
    return tuple(
        (LOW,) * bool(a) + (CROSSING,) * bool(b) + (DISPLACED,) * bool(c)
        for a, b, c in zip(low, across, off, strict=True)
    )


def warnings(ids, previous=None, large_change: int = 8) -> list[str]:
    """Optional remarks. Custom and incomplete positions stay allowed."""
    ids = np.asarray(ids)
    names = [CLASSES[i].name for i in ids]
    out = []
    for color in ("white", "black"):
        kings = names.count(f"{color}_king")
        if kings == 0:
            out.append(f"No {color} king")
        elif kings > 1:
            out.append(f"{kings} {color} kings")
    occupied = int((ids > 0).sum())
    if occupied > 32:
        out.append(f"{occupied} pieces, more than 32")
    if any(names[i].endswith("pawn") for i in (*range(8), *range(56, 64))):
        out.append("Pawn on a terminal rank")
    if previous is not None:
        changed = int((np.asarray(previous) != ids).sum())
        if changed > large_change:
            out.append(f"{changed} squares changed at once")
        elif changed == 1:
            # Every move changes two squares. A held piece may be out of sight.
            out.append("Only one square changed")
    return out


def suspicious_kings(ids) -> list[int]:
    """Indices of kings whose color appears more than once."""
    ids = np.asarray(ids)
    return [
        int(i)
        for k in (6, 12)
        if (ids == k).sum() > 1
        for i in np.flatnonzero(ids == k)
    ]
