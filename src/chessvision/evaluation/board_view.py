"""Board pictures shared by the report and the inspector."""

from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision.dataset.board_renderer import render
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.models import Recipe
from chessvision.visualization.render import WHITE, label

from . import artwork
from .generation import read_rgb

GOOD, BAD = (120, 170, 40), (60, 50, 225)


def original(dataset: Path, board: dict, size: int) -> np.ndarray:
    """Stored BGR board without its outer border."""
    x, y, w, h = board["box"]
    image = read_rgb(dataset / f"boards/{board['domain']}/{board['pair_id']}.png")
    crop = image[y : y + h, x : x + w, ::-1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def square_at(index: int, orientation: str) -> int:
    return index ^ (56 if orientation == "white" else 7)


def predicted_board(ids, board: dict, size: int) -> np.ndarray:
    """Draw raw predictions. Illegal positions are shown unchanged."""
    recipe = board["recipe"]
    position = chess.Board(None)
    for index, c in enumerate(ids):
        if c:
            position.set_piece_at(
                square_at(index, recipe["orientation"]),
                chess.Piece.from_symbol(CLASSES[int(c)].symbol),
            )
    view = render(
        position,
        Recipe(recipe["theme"], recipe["style"], size, recipe["orientation"]),
        artwork.Artwork,
    )
    return view.image


def frames(image, marked, wrong, selected=None) -> np.ndarray:
    """Frame marked squares. Wrong squares also get a cross, not only a color."""
    out = image.copy()
    unit = image.shape[0] // 8
    for index in np.flatnonzero(marked):
        row, col = divmod(int(index), 8)
        x, y = col * unit, row * unit
        color = BAD if wrong[index] else GOOD
        thick = 3 if wrong[index] else 1
        cv2.rectangle(out, (x + 2, y + 2), (x + unit - 3, y + unit - 3), color, thick)
        if wrong[index]:
            a, b = x + unit - 15, y + 6
            cv2.line(out, (a, b), (a + 8, b + 8), color, 2, cv2.LINE_AA)
            cv2.line(out, (a + 8, b), (a, b + 8), color, 2, cv2.LINE_AA)
    if selected is not None:
        row, col = divmod(selected, 8)
        a = (col * unit, row * unit)
        cv2.rectangle(out, a, (a[0] + unit - 1, a[1] + unit - 1), (0, 200, 255), 4)
    return out


def confidence_board(confidence, wrong, size: int) -> np.ndarray:
    """One hue: darker is more confident. Wrong squares are framed."""
    unit = size // 8
    out = np.zeros((size, size, 3), np.uint8)
    light, dark = np.array((250, 243, 235.0)), np.array((120, 60, 20.0))
    for index, value in enumerate(confidence):
        row, col = divmod(index, 8)
        # The lowest possible maximum of 13 probabilities is 1/13.
        t = (float(value) - 1 / 13) / (12 / 13)
        fill = (light + (dark - light) * t).round()
        y, x = row * unit, col * unit
        out[y : y + unit, x : x + unit] = fill
        text = f"{100 * np.floor(100 * value) / 100:.0f}"
        label(
            out,
            text,
            x + unit // 4,
            y + round(unit * 0.62),
            unit / 105,
            WHITE if t > 0.45 else (40, 30, 20),
        )
    return frames(out, wrong, wrong)
