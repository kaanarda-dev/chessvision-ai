"""Original evaluation-only piece styles and board themes.

These names never enter dataset.piece_assets.STYLES or dataset.themes.THEMES. The
training generator draws from those tuples, so extending them would silently change
every seeded dataset. Piece colors equal the training colors on purpose: styles
change shape, themes change color.
"""

from functools import lru_cache
from hashlib import sha256

import cv2
import numpy as np

from chessvision.dataset import piece_assets, themes
from chessvision.processing.image_converter import Image

NEW_STYLES = ("monolith", "heritage", "contour", "cutout", "signal")
DESCRIPTIONS = dict(
    monolith="Minimal geometry: straight edges, circles, no curved bodies",
    heritage="Traditional turned profiles: smooth curves, collars, stepped base",
    contour="Bold outline: squat bodies, very thick border, few details",
    cutout="Flat silhouette: hairline border, details are transparent gaps",
    signal="Simplified modern icons: rounded strokes above a separate bar",
)
# Border radius in 400-pixel sprite space. Training styles use 6 to 10.
BORDER = dict(monolith=5, heritage=6, contour=19, cutout=4, signal=8)

# Light, dark (BGR) and a material that no training theme uses.
NEW_THEMES = {
    "sakura": ((228, 216, 252), (122, 92, 208), "hatch"),
    "solar": ((168, 236, 255), (48, 168, 236), "dots"),
    "ember": ((98, 108, 178), (46, 44, 104), "brushed"),
    "paper": ((224, 231, 235), (176, 185, 192), "fiber"),
    "iris": ((246, 190, 172), (104, 100, 98), "glow"),
}
ALL_STYLES = piece_assets.STYLES + NEW_STYLES
ALL_THEMES = {**themes.THEMES, **NEW_THEMES}


def _spline(points, closed=True, steps=14):
    """Catmull-Rom curve through the given points."""
    p = np.array(points, np.float64)
    n = len(p)
    out = []
    for i in range(n if closed else n - 1):
        if closed:
            a, b, c, d = (p[(i + k) % n] for k in (-1, 0, 1, 2))
        else:
            a, b, c, d = (p[min(max(i + k, 0), n - 1)] for k in (-1, 0, 1, 2))
        t = np.linspace(0, 1, steps, endpoint=False)[:, None]
        out.append(
            0.5
            * (
                2 * b
                + (c - a) * t
                + (2 * a - 5 * b + 4 * c - d) * t**2
                + (3 * b - a - 3 * c + d) * t**3
            )
        )
    if not closed:
        out.append(p[-1:])
    return np.concatenate(out)


class _Pen:
    """Fill, dark detail and transparent gap layers in a 100-unit space."""

    def __init__(self):
        self.fill, self.line, self.gap = (np.zeros((400, 400), np.uint8) for _ in "abc")

    @staticmethod
    def _px(points):
        return np.rint(np.array(points, np.float64) * 4).astype(np.int32)

    def poly(self, *points, layer="fill"):
        cv2.fillPoly(getattr(self, layer), [self._px(points)], 255)

    def blob(self, *points, layer="fill"):
        cv2.fillPoly(getattr(self, layer), [self._px(_spline(points))], 255)

    def turned(self, *profile, smooth=True):
        """Mirror (y, half width) pairs around the vertical axis."""
        right = [(50 + w, y) for y, w in profile]
        if smooth:
            right = _spline(right, closed=False).tolist()
        self.poly(*right, *[(100 - x, y) for x, y in reversed(right)])

    def disk(self, x, y, r, layer="fill"):
        center = (round(x * 4), round(y * 4))
        cv2.circle(getattr(self, layer), center, round(r * 4), 255, -1)

    def ring(self, x, y, r, width):
        center = (round(x * 4), round(y * 4))
        cv2.circle(self.fill, center, round(r * 4), 255, round(width * 4))

    def stroke(self, *points, width=2.0, layer="line", smooth=False):
        if smooth:
            points = _spline(points, closed=False)
        cv2.polylines(
            getattr(self, layer), [self._px(points)], False, 255, round(width * 4)
        )

    def box(self, x0, y0, x1, y1, layer="fill"):
        self.poly((x0, y0), (x1, y0), (x1, y1), (x0, y1), layer=layer)


def _monolith(d: _Pen, kind: str) -> None:
    if kind == "p":
        d.poly((50, 40), (74, 86), (26, 86))
        d.disk(50, 35, 13)
    elif kind == "r":
        d.box(27, 34, 73, 86)
        for x in (27, 44, 61):
            d.box(x, 20, x + 12, 36)
        d.stroke((27, 46), (73, 46))
    elif kind == "n":
        d.poly((30, 86), (76, 86), (76, 40), (56, 14), (48, 26), (18, 46), (24, 60),
               (50, 54))  # fmt: skip
        d.disk(50, 37, 3, layer="line")
    elif kind == "b":
        d.poly((50, 12), (70, 54), (30, 54))
        d.poly((42, 54), (58, 54), (58, 74), (42, 74))
        d.box(28, 74, 72, 86)
        d.stroke((44, 46), (58, 30), width=3)
    elif kind == "q":
        d.poly((18, 24), (34, 44), (50, 20), (66, 44), (82, 24), (70, 72), (30, 72))
        d.box(26, 74, 74, 86)
        d.disk(50, 16, 5)
        d.stroke((30, 73), (70, 73))
    else:
        d.poly((26, 44), (74, 44), (66, 74), (34, 74))
        d.box(26, 76, 74, 86)
        d.box(45, 10, 55, 44)
        d.box(35, 19, 65, 28)
        d.stroke((34, 75), (66, 75))
        d.stroke((50, 50), (50, 68))


def _heritage(d: _Pen, kind: str) -> None:
    wide = 27 if kind == "p" else 32
    d.turned((79, wide - 5), (82, wide), (87, wide), (88, wide - 1))
    d.stroke((50 - wide, 82), (50 + wide, 82), width=1.5)
    if kind == "p":
        d.turned((44, 5), (50, 7), (62, 9), (72, 15), (80, 21))
        d.disk(50, 33, 11.5)
        d.turned((43, 12), (46, 15), (49, 12))
        d.stroke((38, 48), (62, 48), width=1.5)
        return
    if kind == "n":
        d.blob((31, 80), (36, 66), (47, 55), (50, 46), (41, 48), (30, 56), (22, 54),
               (20, 47), (28, 36), (35, 25), (38, 12), (46, 19), (60, 22), (73, 36),
               (78, 56), (74, 80))  # fmt: skip
        d.stroke((52, 24), (63, 36), (67, 52), (64, 74), smooth=True, width=1.6)
        d.stroke((58, 25), (70, 40), (73, 60), smooth=True, width=1.2)
        d.disk(39, 32, 2, layer="line")
        d.stroke((24, 50), (29, 47), width=1.4)
        return
    d.turned((40, 9), (52, 9), (64, 12), (74, 19), (80, 27))
    d.stroke((29, 77), (71, 77), width=1.5)
    if kind == "b":
        d.blob((50, 15), (60, 26), (64, 38), (58, 48), (42, 48), (36, 38), (40, 26))
        d.disk(50, 13, 3.6)
        d.turned((48, 14), (51, 18), (54, 14))
        d.stroke((53, 22), (58, 34), width=2.4)
        d.stroke((34, 51), (66, 51), width=1.5)
    elif kind == "r":
        d.turned((30, 24), (38, 23), (45, 13), (60, 13), (72, 18), (80, 27))
        for x0, x1 in ((26, 37), (43, 57), (63, 74)):
            d.box(x0, 20, x1, 32)
        d.stroke((28, 37), (72, 37), width=1.5)
        d.stroke((37, 47), (63, 47), width=1.5)
    elif kind == "q":
        d.poly((24, 25), (34, 38), (37, 19), (46, 36), (50, 17), (54, 36), (63, 19),
               (66, 38), (76, 25), (66, 50), (34, 50))  # fmt: skip
        for x, y in ((24, 24), (37, 18), (50, 15), (63, 18), (76, 24)):
            d.disk(x, y, 3.4)
        d.turned((49, 17), (52, 20), (55, 16))
        d.stroke((32, 52), (68, 52), width=1.5)
    else:
        d.blob((50, 31), (62, 26), (74, 33), (70, 46), (62, 52), (38, 52), (30, 46),
               (26, 33), (38, 26))  # fmt: skip
        d.poly((47.5, 30), (48.5, 20), (40, 21), (40, 14), (48, 15.5), (46.5, 8),
               (53.5, 8), (52, 15.5), (60, 14), (60, 21), (51.5, 20),
               (52.5, 30))  # fmt: skip
        d.turned((51, 17), (54, 20), (57, 16))
        d.stroke((50, 34), (50, 49), width=1.5)
        d.stroke((32, 54), (68, 54), width=1.5)


def _contour(d: _Pen, kind: str) -> None:
    if kind == "p":
        d.blob((50, 30), (62, 38), (60, 50), (70, 66), (72, 82), (28, 82), (30, 66),
               (40, 50), (38, 38))  # fmt: skip
    elif kind == "r":
        d.poly((26, 24), (39, 24), (39, 33), (45, 33), (45, 24), (55, 24), (55, 33),
               (61, 33), (61, 24), (74, 24), (74, 46), (68, 50), (74, 82), (26, 82),
               (32, 50), (26, 46))  # fmt: skip
    elif kind == "n":
        d.poly((30, 82), (38, 60), (22, 58), (21, 44), (44, 24), (48, 17), (56, 24),
               (72, 40), (74, 82))  # fmt: skip
        d.disk(46, 39, 3.4, layer="line")
    elif kind == "b":
        d.blob((50, 19), (66, 40), (64, 54), (60, 62), (72, 82), (28, 82), (40, 62),
               (36, 54), (34, 40))  # fmt: skip
        d.stroke((50, 32), (50, 52), width=4)
        d.stroke((41, 42), (59, 42), width=4)
    elif kind == "q":
        d.poly((20, 30), (35, 44), (39, 22), (50, 40), (61, 22), (65, 44), (80, 30),
               (72, 82), (28, 82))  # fmt: skip
        d.stroke((32, 68), (68, 68), width=4)
    else:
        d.poly((44, 18), (56, 18), (56, 26), (66, 26), (66, 36), (56, 36), (56, 44),
               (77, 44), (71, 82), (29, 82), (23, 44), (44, 44), (44, 36), (34, 36),
               (34, 26), (44, 26))  # fmt: skip
        d.stroke((32, 68), (68, 68), width=4)


def _cutout(d: _Pen, kind: str) -> None:
    d.blob((24, 88), (27, 80), (50, 78), (73, 80), (76, 88), (50, 89))
    d.stroke((20, 76), (80, 76), width=3, layer="gap")
    if kind == "p":
        d.turned((46, 6), (60, 9), (75, 20))
        d.blob((50, 24), (63, 36), (50, 48), (37, 36))
    elif kind == "r":
        d.turned((22, 26), (40, 26), (46, 17), (74, 22), smooth=False)
        d.box(38, 18, 44, 32, layer="gap")
        d.box(56, 18, 62, 32, layer="gap")
        d.stroke((20, 43), (80, 43), width=2.5, layer="gap")
    elif kind == "n":
        d.blob((34, 75), (35, 62), (45, 50), (31, 53), (20, 58), (16, 49), (27, 35),
               (39, 23), (48, 11), (55, 21), (69, 32), (77, 52), (72, 75))  # fmt: skip
        d.stroke((57, 27), (67, 42), (66, 66), smooth=True, width=3, layer="gap")
        d.disk(38, 37, 2.6, layer="gap")
    elif kind == "b":
        d.blob((50, 13), (66, 38), (60, 56), (50, 60), (40, 56), (34, 38))
        d.turned((56, 8), (74, 21))
        d.stroke((50, 38), (70, 20), width=4, layer="gap")
        d.stroke((30, 60), (70, 60), width=2.5, layer="gap")
    elif kind == "q":
        d.blob((17, 27), (32, 40), (50, 42), (68, 40), (83, 27), (71, 74), (29, 74))
        d.disk(17, 22, 5)
        d.disk(83, 22, 5)
        d.disk(50, 28, 8)
        d.stroke((24, 60), (50, 64), (76, 60), smooth=True, width=3, layer="gap")
    else:
        d.blob((28, 42), (50, 36), (72, 42), (68, 74), (32, 74))
        d.box(46, 9, 54, 38)
        d.box(36, 17, 64, 25)
        d.stroke((20, 60), (80, 60), width=3, layer="gap")
        d.stroke((36, 34.5), (64, 34.5), width=2, layer="gap")


def _signal(d: _Pen, kind: str) -> None:
    d.stroke((30, 84), (70, 84), width=8, layer="fill")

    def thick(*points, width=10.0, smooth=False):
        d.stroke(*points, width=width, layer="fill", smooth=smooth)

    if kind == "p":
        d.disk(50, 56, 15)
    elif kind == "r":
        thick((30, 70), (30, 30))
        thick((70, 70), (70, 30))
        thick((50, 50), (50, 30))
        thick((30, 56), (70, 56), width=12)
        thick((30, 70), (70, 70))
    elif kind == "n":
        thick((66, 71), (66, 44), (50, 24), smooth=True, width=17)
        thick((54, 32), (28, 50), width=17)
        d.poly((50, 12), (64, 26), (48, 30))
        d.disk(48, 35, 2.8, layer="line")
    elif kind == "b":
        d.blob((50, 16), (68, 46), (62, 66), (50, 71), (38, 66), (32, 46))
        d.stroke((50, 52), (72, 30), width=5, layer="gap")
    elif kind == "q":
        thick((24, 36), (32, 68), (68, 68), (76, 36), width=10)
        thick((50, 34), (50, 66), width=10)
        for x, y in ((24, 30), (50, 24), (76, 30)):
            d.disk(x, y, 7)
    else:
        thick((50, 16), (50, 52), width=10)
        thick((36, 28), (64, 28), width=10)
        d.blob((26, 70), (28, 56), (50, 48), (72, 56), (74, 70), (50, 72))


_DRAW = dict(
    monolith=_monolith,
    heritage=_heritage,
    contour=_contour,
    cutout=_cutout,
    signal=_signal,
)


@lru_cache(maxsize=60)
def sprite(symbol: str, style: str) -> Image:
    """Same premultiplied BGRA contract as the training sprites."""
    if style not in NEW_STYLES:
        return piece_assets.sprite(symbol, style)
    if symbol not in tuple("pnbrqkPNBRQK"):
        raise ValueError("Invalid piece symbol")
    d = _Pen()
    _DRAW[style](d, symbol.lower())
    fill = np.where(d.gap > 0, 0, d.fill).astype(np.uint8)
    r = BORDER[style]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    alpha = cv2.dilate(fill, kernel)
    white = symbol.isupper()
    outer = (32, 28, 24) if white else (208, 222, 227)
    inner = (244, 248, 253) if white else (50, 40, 35)
    result = np.zeros((400, 400, 4), np.uint8)
    result[alpha > 0] = (*outer, 255)
    result[(fill > 0) & (d.line == 0)] = (*inner, 255)
    return result


@lru_cache(maxsize=480)
def scaled(symbol: str, style: str, size: int) -> Image:
    return cv2.resize(sprite(symbol, style), (size, size), interpolation=cv2.INTER_AREA)


def surface(name: str, side: int, seed: int) -> Image:
    if name not in NEW_THEMES:
        return themes.surface(name, side, seed)
    light, dark, material = NEW_THEMES[name]
    checker = np.array([[light, dark], [dark, light]], np.uint8)
    board = cv2.resize(
        np.tile(checker, (4, 4, 1)), (side, side), interpolation=cv2.INTER_NEAREST
    )
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:384, :384].astype(np.float32)
    if material == "hatch":
        texture = 9 * np.sign(np.sin((x + y) * 0.55 + rng.uniform(0, 6)))
    elif material == "dots":
        a, b = rng.uniform(0, 6, 2)
        texture = -20 * ((np.sin(x * 0.52 + a) * np.sin(y * 0.52 + b)) > 0.45)
    elif material == "brushed":
        streak = rng.normal(0, 1, (384, 24)).astype(np.float32)
        texture = 9 * cv2.resize(streak, (384, 384), interpolation=cv2.INTER_LINEAR)
    elif material == "fiber":
        noise = rng.normal(0, 1, (384, 384)).astype(np.float32)
        texture = 26 * cv2.GaussianBlur(noise, (0, 0), 1.6)
    else:
        a, b = rng.uniform(96, 288, 2)
        texture = 26 - 0.16 * np.hypot(x - a, y - b)
    texture = np.asarray(texture, np.float32)
    delta = cv2.resize(texture, (side, side), interpolation=cv2.INTER_LINEAR)
    return cv2.add(board, cv2.merge([delta] * 3), dtype=cv2.CV_8U)


class Artwork:
    """Known and new designs behind the interface that board_renderer expects."""

    STYLES = ALL_STYLES
    THEMES = ALL_THEMES
    scaled = staticmethod(scaled)
    surface = staticmethod(surface)


def fingerprint() -> str:
    """Hash every new sprite and a fixed sample of every new surface."""
    digest = sha256()
    for style in NEW_STYLES:
        for symbol in "PNBRQKpnbrqk":
            digest.update(sprite(symbol, style).tobytes())
    for theme in NEW_THEMES:
        digest.update(surface(theme, 512, 0).tobytes())
    return digest.hexdigest()
