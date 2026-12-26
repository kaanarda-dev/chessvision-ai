"""Screenshots drawn with the project's own artwork. No external picture."""

import chess
import numpy as np

from chessvision.dataset.board_renderer import render
from chessvision.dataset.models import Recipe
from chessvision.dataset.themes import THEMES
from chessvision.evaluation.board_view import square_at

LIGHT, DARK = (np.array(c, np.uint8) for c in THEMES["garden"][:2])
MARK = dict(light=(110, 235, 245), dark=(60, 200, 185))


def screenshot(fen, orientation="white", size=512, margin=8, marked=(), shift=0):
    """BGR picture with a plain frame. marked squares get a flat highlight."""
    board = chess.Board(fen)
    image = render(board, Recipe("garden", "regent", size, orientation)).image.copy()
    unit = size // 8
    for index in range(64):
        if chess.square_name(square_at(index, orientation)) in marked:
            r, c = divmod(index, 8)
            tile = image[r * unit : (r + 1) * unit, c * unit : (c + 1) * unit]
            light = (r + c) % 2 == 0
            flat = (tile == (LIGHT if light else DARK)).all(2)
            tile[flat] = MARK["light" if light else "dark"]
    out = np.full((size + 2 * margin, size + 2 * margin, 3), 40 + shift, np.uint8)
    out[margin : margin + size, margin : margin + size] = image
    return out, (margin, margin, size, size)


def add(store, session, row, size=512, **changes):
    """Accept one planned position as a reviewer would."""
    image, box = screenshot(
        row["fen"], row["orientation"], size, marked=row["highlighted"]
    )
    return store.accept(
        image,
        box,
        row["fen"],
        row["orientation"],
        session,
        **dict(
            reviewer="tester",
            category=row["category"] if row["purpose"] == "training" else None,
            game_id=row["game_id"],
        )
        | changes,
    )
