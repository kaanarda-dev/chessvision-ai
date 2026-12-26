"""Pictures of real boards for the report and the inspector. Local use only."""

import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.piece_assets import STYLES
from chessvision.dataset.themes import THEMES

from ..board_view import BAD, GOOD, confidence_board, frames, predicted_board
from .analysis import RealResults
from .annotation import complete
from .importer import read_image

REFERENCE, AUTOMATIC = (70, 190, 60), (50, 60, 235)


def crop(found: RealResults, row: dict, box, size: int) -> np.ndarray:
    """BGR board inside one box, from the unchanged screenshot."""
    image, (x, y, w, h) = complete(read_image(found.root / row["path"]), box)
    return cv2.resize(
        image[y : y + h, x : x + w], (size, size), interpolation=cv2.INTER_AREA
    )


def drawn(ids, row: dict, size: int) -> np.ndarray:
    """Position in the project's own artwork, legal or not."""
    recipe = dict(
        theme=next(iter(THEMES)), style=STYLES[0], orientation=row["orientation"]
    )
    return predicted_board(np.maximum(ids, 0), dict(recipe=recipe), size)


def boundaries(found: RealResults, row: dict, size: int) -> np.ndarray:
    """Reference (green) and automatic (red) boundary on the full screenshot."""
    image, box = complete(read_image(found.root / row["path"]), row["box"])
    dx, dy = box[0] - row["box"][0], box[1] - row["box"][1]
    scale = size / max(image.shape[:2])
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    detected = found.detections[row["id"]]["box"]
    for shape, color, thick in ((box, REFERENCE, 5), (detected, AUTOMATIC, 2)):
        if shape is None:
            continue
        x, y, w, h = shape
        if color == AUTOMATIC:
            x, y = x + dx, y + dy
        a = (round(x * scale) + 2, round(y * scale) + 2)
        b = (round((x + w) * scale) - 3, round((y + h) * scale) - 3)
        cv2.rectangle(out, a, b, color, thick)
    full = np.full((size, size, 3), 40, np.uint8)
    full[: out.shape[0], : out.shape[1]] = out[:size, :size]
    return full


def small(found: RealResults, row: dict, y, p, size: int, *, marks=True, selected=None):
    """A 3x3 preview with frames around right and wrong squares."""
    out = crop(found, row, row["box"], size)
    if marks:
        z, unit = p.argmax(-1), size // 3
        for i in np.flatnonzero(y >= 0):
            r, c = divmod(int(i), 3)
            good = z[i] == y[i]
            a = (c * unit + 3, r * unit + 3)
            b = ((c + 1) * unit - 4, (r + 1) * unit - 4)
            cv2.rectangle(out, a, b, GOOD if good else BAD, 1 if good else 4)
            if not good:
                cv2.line(out, (b[0] - 18, a[1] + 6), (b[0] - 6, a[1] + 18), BAD, 2)
                cv2.line(out, (b[0] - 6, a[1] + 6), (b[0] - 18, a[1] + 18), BAD, 2)
    if selected is not None:
        unit = size // 3
        r, c = divmod(selected, 3)
        cv2.rectangle(
            out,
            (c * unit, r * unit),
            ((c + 1) * unit - 1, (r + 1) * unit - 1),
            (0, 200, 255),
            4,
        )
    return out


def letter(index: int) -> str:
    """FEN letter, a dot for empty and a question mark for unknown."""
    return "?" if index < 0 else CLASSES[int(index)].symbol or "."


__all__ = [
    "boundaries",
    "confidence_board",
    "crop",
    "drawn",
    "frames",
    "small",
    "letter",
]
