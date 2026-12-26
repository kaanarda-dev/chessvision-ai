"""Original vector-like silhouettes drawn in a 100-unit design space."""

from functools import lru_cache

import cv2
import numpy as np

from chessvision.processing.image_converter import Image

STYLES = ("regent", "facet", "vault", "spire", "seal")
ASSETS = {
    name: dict(
        id=f"cv-{name}-1",
        origin="ChessVision procedural artwork",
        attribution="ChessVision AI",
        license="project-owned original",
    )
    for name in STYLES
}


@lru_cache(maxsize=60)
def sprite(symbol: str, style: str) -> Image:
    """Premultiplied BGR + coverage. All edges are supersampled before resizing."""
    if symbol not in tuple("pnbrqkPNBRQK"):
        raise ValueError("Invalid piece symbol")
    s = STYLES.index(style)
    fill = np.zeros((400, 400), np.uint8)
    line = np.zeros_like(fill)

    def points(coords):
        return np.int32(np.array(coords) * 4)

    def poly(*coords):
        cv2.fillPoly(fill, [points(coords)], 255)

    def oval(x, y, a, b):
        cv2.ellipse(fill, (x * 4, y * 4), (a * 4, b * 4), 0, 0, 360, 255, -1)

    def stroke(*coords, width=2):
        cv2.polylines(line, [points(coords)], False, 255, width * 4)

    # Bell, cut crystal, round arcade, tall stem and inset medallion.
    if s == 0:
        poly(
            (39, 40),
            (61, 40),
            (60, 57),
            (66, 70),
            (78, 78),
            (22, 78),
            (34, 70),
            (40, 57),
        )
        oval(50, 82, 33, 7)
        stroke((23, 78), (77, 78))
    elif s == 1:
        poly(
            (50, 34),
            (71, 47),
            (62, 65),
            (84, 79),
            (74, 88),
            (26, 88),
            (16, 79),
            (38, 65),
            (29, 47),
        )
        stroke((17, 79), (50, 70), (83, 79))
        stroke((50, 44), (41, 65), (50, 70))
    elif s == 2:
        oval(50, 66, 25, 20)
        oval(50, 49, 20, 15)
        oval(50, 82, 34, 8)
        stroke((20, 79), (38, 75), (62, 75), (80, 79))
        stroke((37, 69), (40, 61), (50, 58), (60, 61), (63, 69))
    elif s == 3:
        poly(
            (34, 37),
            (66, 37),
            (56, 52),
            (56, 66),
            (70, 78),
            (30, 78),
            (44, 66),
            (44, 52),
        )
        poly((19, 86), (28, 77), (72, 77), (81, 86))
        stroke((30, 77), (70, 77))
        stroke((43, 56), (57, 56))
    else:
        poly((23, 83), (39, 56), (61, 56), (77, 83))
        stroke((30, 74), (70, 74))
    kind = symbol.lower()
    if kind == "p":
        if s == 1:
            poly((50, 17), (67, 31), (58, 51), (42, 51), (33, 31))
        elif s == 3:
            oval(50, 31, 12, 16)
            poly((38, 41), (62, 41), (65, 48), (35, 48))
        else:
            oval(50, 33 if s != 4 else 42, (16, 14, 20, 12, 14)[s], 16)
        if s == 4:
            oval(50, 56, 8, 13)
        stroke((35, 47 if s != 4 else 57), (65, 47 if s != 4 else 57))
    elif kind == "n":
        if s == 1:
            poly(
                (22, 72),
                (46, 48),
                (23, 54),
                (13, 43),
                (39, 19),
                (58, 12),
                (55, 22),
                (75, 34),
                (81, 71),
            )
        elif s == 3:
            poly(
                (27, 70),
                (44, 41),
                (23, 49),
                (17, 42),
                (40, 18),
                (38, 9),
                (54, 18),
                (69, 26),
                (63, 35),
                (75, 48),
                (69, 65),
                (77, 73),
            )
        else:
            poly(
                (25, 73),
                (41, 55),
                (44, 42),
                (29, 52),
                (18, 51),
                (14, 43),
                (32, 26),
                (34, 14),
                (44, 19),
                (53, 11),
                (56, 21),
                (69, 28),
                (78, 44),
                (80, 70),
                (68, 77),
            )
            if s == 2:
                oval(59, 51, 23, 27)
                oval(27, 44, 15, 9)
        stroke((51, 26), (63, 34), (69, 50), (68, 65))
        stroke((35, 32), (40, 31), width=3)
        stroke((18, 46), (22, 45))
        stroke((27, 71), (46, 52), (51, 42))
    elif kind == "b":
        if s in (1, 3):
            poly((50, 12), (69, 36), (62, 49), (38, 49), (31, 36))
        else:
            oval(50, 36, 19 if s == 2 else 16, 18)
            poly((50, 14), (65, 31), (35, 31))
        oval(50, 14, 4, 4)
        stroke((56, 24), (44, 39), width=3)
        stroke((31, 47), (50, 51), (69, 47))
        if s == 4:
            oval(50, 56, 9, 10)
    elif kind == "r":
        left = (21, 17, 18, 26, 25)[s]
        for i in range(3 if s != 1 else 4):
            n = 3 if s != 1 else 4
            a = left + round(i * (100 - 2 * left + 5) / n)
            b = left + round((i + 1) * (100 - 2 * left + 5) / n) - 5
            poly((a, 19), (b, 19), (b, 36), (a, 36))
        poly((left, 32), (100 - left, 32), (68, 49), (66, 65), (34, 65), (32, 49))
        stroke((left, 34), (100 - left, 34))
        stroke((32, 44), (68, 44))
        if s in (2, 4):
            stroke((44, 62), (44, 54), (50, 50), (56, 54), (56, 62))
    elif kind == "q":
        tips = [(17, 24), (34, 18), (50, 13), (66, 18), (83, 24)]
        if s in (1, 3):
            tips = [(18, 17), (50, 10), (82, 17)]
        crown = []
        for i, (x, y) in enumerate(tips):
            if i:
                crown.append(((x + tips[i - 1][0]) // 2, 39 if s != 2 else 32))
            crown.append((x, y))
            if s != 1:
                oval(x, y, 4 if s != 2 else 6, 4 if s != 2 else 6)
        poly(*crown, (65, 54), (35, 54))
        stroke((30, 43), (50, 47), (70, 43))
        stroke((34, 50), (66, 50))
    else:
        poly(
            (46, 9),
            (54, 9),
            (54, 17),
            (63, 17),
            (63, 24),
            (54, 24),
            (54, 39),
            (46, 39),
            (46, 24),
            (37, 24),
            (37, 17),
            (46, 17),
        )
        if s == 1:
            poly((17, 36), (34, 27), (50, 35), (66, 27), (83, 36), (65, 58), (35, 58))
        elif s == 3:
            poly((21, 30), (50, 40), (79, 30), (62, 55), (38, 55))
        else:
            oval(35, 41, 16, 13)
            oval(65, 41, 16, 13)
            oval(50, 48, 18, 13)
        stroke((50, 30), (50, 48))
        stroke((29, 48), (50, 54), (71, 48))
    if s == 4:
        for layer in (fill, line):
            icon = cv2.resize(layer, (268, 268), interpolation=cv2.INTER_NEAREST)
            layer.fill(0)
            layer[72:340, 66:334] = icon
        cv2.circle(fill, (200, 200), 152, 255, 14)
    width = (8, 9, 10, 6, 7)[s]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width * 2 + 1,) * 2)
    alpha = cv2.dilate(fill, kernel)
    outer = (32, 28, 24) if symbol.isupper() else (208, 222, 227)
    inner = (244, 248, 253) if symbol.isupper() else (50, 40, 35)
    rgba = np.zeros((400, 400, 4), np.uint8)
    rgba[alpha > 0] = (*outer, 255)
    rgba[(fill > 0) & (line == 0)] = (*inner, 255)
    return rgba


@lru_cache(maxsize=240)
def scaled(symbol: str, style: str, size: int) -> Image:
    return cv2.resize(sprite(symbol, style), (size, size), interpolation=cv2.INTER_AREA)
