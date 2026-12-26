"""Exact-geometry BGR boards rendered without detector or labeler access."""

from dataclasses import dataclass
from random import Random

import chess
import cv2
import numpy as np

from chessvision.processing.image_converter import Image

from .models import Plan, Recipe
from .piece_assets import STYLES, scaled
from .themes import THEMES, surface


@dataclass
class Rendered:
    image: Image
    box: tuple[int, int, int, int]
    symbols: tuple[str | None, ...]
    coverage: tuple[float, ...]


def recipe_for(plan: Plan, index: int, split: str) -> Recipe:
    rng = Random(f"{plan.seed}:render:{index}")
    styles = STYLES
    if plan.protocol == "style":
        styles = STYLES[-1:] if split == "test" else STYLES[:-1]
    return Recipe(
        rng.choice(tuple(THEMES)),
        rng.choice(styles),
        rng.choice(plan.resolutions),
        rng.choice(("white", "black")),
        rng.choice((0, 0, 6, 12)),
        rng.random() < 0.3,
        rng.choice((0.78, 0.84, 0.90, 0.96)),
        rng.choice((-0.03, 0, 0.03)),
        rng.choice((-0.03, 0, 0.03)),
        rng.randrange(2**31),
    )


def render(board: chess.Board, recipe: Recipe, artwork=None) -> Rendered:
    """Renderer uses numeric chess indices. Grid labeling uses algebraic names.

    artwork supplies other STYLES, THEMES, scaled and surface. Generation of
    training data never passes it.
    """
    styles, palettes, piece_image, ground = (
        (artwork.STYLES, artwork.THEMES, artwork.scaled, artwork.surface)
        if artwork
        else (STYLES, THEMES, scaled, surface)
    )
    n = recipe.resolution
    if (
        recipe.orientation not in ("white", "black")
        or recipe.style not in styles
        or recipe.theme not in palettes
        or type(n) is not int
        or not 256 <= n <= 2048
        or n % 8
        or not 0.6 <= recipe.scale <= 1
        or max(abs(recipe.dx), abs(recipe.dy)) > 0.05
        or type(recipe.border) is not int
        or not 0 <= recipe.border <= 128
    ):
        raise ValueError("Invalid rendering parameters")
    image = ground(recipe.theme, n, recipe.material_seed)
    unit = n // 8
    size = round(unit * recipe.scale)
    a = round((unit - size) / 2 + recipe.dx * unit)
    b = round((unit - size) / 2 + recipe.dy * unit)
    symbols = []
    coverage = []
    for i in range(64):
        row, col = divmod(i, 8)
        square = i ^ (56 if recipe.orientation == "white" else 7)
        piece = board.piece_at(square)
        symbols.append(piece.symbol() if piece else None)
        tile = image[row * unit : (row + 1) * unit, col * unit : (col + 1) * unit]
        if recipe.labels and (col == 0 or row == 7):
            coord = chess.square_name(square)
            color = palettes[recipe.theme][1 - (row + col) % 2]
            if col == 0:
                cv2.putText(
                    tile,
                    coord[1],
                    (1, round(unit * 0.13)),
                    0,
                    unit / 205,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            if row == 7:
                cv2.putText(
                    tile,
                    coord[0],
                    (round(unit * 0.885), unit - 2),
                    0,
                    unit / 205,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        if not piece:
            coverage.append(0.0)
            continue
        sprite = piece_image(piece.symbol(), recipe.style, size)
        x, y, w, h = cv2.boundingRect(sprite[:, :, 3].copy())
        if min(a + x, b + y) <= 0 or max(a + x + w, b + y + h) >= unit:
            raise ValueError("Clipped piece silhouette")
        src = sprite[y : y + h, x : x + w]
        dst = tile[b + y : b + y + h, a + x : a + x + w]
        alpha = src[:, :, 3:4].astype(np.uint16)
        dst[:] = np.minimum(255, src[:, :, :3] + (dst * (255 - alpha) + 127) // 255)
        coverage.append(float(alpha.mean() * w * h / (255 * unit * unit)))
    border = recipe.border
    if border:
        image = cv2.copyMakeBorder(
            image,
            border,
            border,
            border,
            border,
            cv2.BORDER_CONSTANT,
            value=(39, 31, 25),
        )
    return Rendered(image, (border, border, n, n), tuple(symbols), tuple(coverage))
