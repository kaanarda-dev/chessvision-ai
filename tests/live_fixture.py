"""A template recognizer trained on project artwork only."""

import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.square_processor import batch
from chessvision.live.inference_engine import TemplateEngine
from chessvision.live.placement import Placement
from chessvision.live.scenes import Painter, Scene
from chessvision.specialist.matching import Matcher

NAMES = [c.name for c in CLASSES]
FENS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "nbqkbnrr/pppppppp/8/8/8/8/PPPPPPPP/NBQKBNRR",
)


def squares_of(painter, scene) -> tuple[np.ndarray, np.ndarray]:
    grid = GridExtractor(GridConfig()).extract(painter.draw(scene), scene.box)
    labels = np.array([NAMES.index(c) for c in scene.visible])
    return batch(grid, mode="rgb"), labels


def references(painter) -> tuple[np.ndarray, np.ndarray]:
    parts = [
        squares_of(painter, Scene(fen=fen, marked=marked))
        for fen in FENS
        for marked in ((), tuple(f"{c}{r}" for c in "abcdefgh" for r in range(1, 9)))
    ]
    x = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    _, keep = np.unique(x.reshape(len(x), -1), axis=0, return_index=True)
    return x[np.sort(keep)], y[np.sort(keep)]


def make_engine(painter=None) -> tuple[Painter, TemplateEngine]:
    painter = painter or Painter.from_artwork()
    x, y = references(painter)
    return painter, TemplateEngine(Matcher(x, y), dict(gpu="CPU"), Placement(x, y))
