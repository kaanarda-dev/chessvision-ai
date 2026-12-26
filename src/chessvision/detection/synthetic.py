"""Original, deterministic procedural scenes. No external assets or desktop."""

from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np

from chessvision.processing.image_converter import Image

from .models import Box, corners

type Color = tuple[int, int, int]
NEGATIVES = (
    "blank",
    "rectangles",
    "spreadsheet",
    "grid",
    "text",
    "checker",
    "panels",
    "partial",
    "stripes",
    "non8",
)
THEMES = (
    ((215, 235, 244), (68, 112, 150)),
    ((180, 220, 210), (67, 125, 87)),
    ((190, 141, 96), (100, 67, 52)),
    ((91, 83, 79), (44, 37, 31)),
    ((246, 248, 251), (185, 185, 188)),
    ((137, 139, 144), (122, 124, 129)),
    ((201, 162, 74), (72, 112, 223)),
)
CANVASES = (
    (640, 480),
    (900, 700),
    (1280, 720),
    (1366, 768),
    (1600, 900),
    (1920, 1080),
    (800, 1000),
    (1024, 768),
)


@dataclass(frozen=True)
class Scene:
    seed: int = 0
    canvas: tuple[int, int] = (960, 640)
    position: tuple[int, int] = (100, 60)
    size: int = 512
    light: Color = THEMES[0][0]
    dark: Color = THEMES[0][1]
    background: Color = (37, 32, 30)
    border: int = 0
    labels: bool = False
    highlights: int = 0
    pieces: int = 0
    noise: float = 0
    brightness: float = 0
    contrast: float = 1
    scale: float = 1
    ui: bool = False
    kind: str = "board"

    @property
    def box(self) -> Box | None:
        if self.kind != "board":
            return None
        side = round(self.size * self.scale)
        return (*self.position, side, side)

    def annotation(self) -> dict:
        return dict(
            parameters=asdict(self),
            bounding_box=self.box,
            corners=corners(self.box) if self.box else (),
            square_size=self.box[2] / 8 if self.box else None,
        )


def _pattern(scene: Scene, rng: np.random.Generator, count: int) -> Image:
    size = scene.size
    tile = np.empty((size, size, 3), np.uint8)
    edges = np.rint(np.linspace(0, size, count + 1)).astype(int)
    pieces = set(rng.choice(count * count, scene.pieces, replace=False))
    highlights = set(rng.choice(count * count, scene.highlights, replace=False))
    for row in range(count):
        for col in range(count):
            n = row * count + col
            x, x2 = edges[col : col + 2]
            y, y2 = edges[row : row + 2]
            color = scene.light if (row + col) % 2 == 0 else scene.dark
            if n in highlights:
                color = (44, 204, 217)
            tile[y:y2, x:x2] = color
            s = int(min(x2 - x, y2 - y))
            if n in pieces:
                ink, rim = (
                    ((235, 240, 240), (25, 25, 25))
                    if n % 3
                    else ((32, 33, 39), (182, 183, 192))
                )
                # Pawn, tower and asymmetric silhouettes with contrasting outlines.
                kind = int(rng.integers(3))
                top = [
                    [(0.28, 0.19), (0.35, 0.4), (0.64, 0.4), (0.72, 0.19)],
                    [(0.23, 0.14), (0.24, 0.38), (0.75, 0.38), (0.77, 0.14)],
                    [(0.27, 0.33), (0.5, 0.12), (0.68, 0.21), (0.74, 0.43)],
                ][kind]
                poly = [
                    (0.5, 0.4),
                    (0.37, 0.44),
                    (0.29, 0.72),
                    (0.17, 0.8),
                    (0.17, 0.87),
                    (0.83, 0.87),
                    (0.83, 0.8),
                    (0.71, 0.72),
                    (0.63, 0.44),
                ]
                for points in (poly, top):
                    outline = (np.array(points) * s + [x, y]).astype(np.int32)
                    cv2.fillPoly(tile, [outline], ink, cv2.LINE_AA)
                    cv2.polylines(
                        tile, [outline], True, rim, max(1, s // 36), cv2.LINE_AA
                    )
                if kind == 0:
                    cv2.circle(
                        tile,
                        (int(x + s * 0.5), int(y + s * 0.3)),
                        max(1, s // 6),
                        ink,
                        -1,
                    )
            if scene.labels and (row == count - 1 or col == 0):
                text = str(count - row) if col == 0 else chr(97 + col)
                cv2.putText(
                    tile,
                    text,
                    (int(x + 1), int(y2 - 2)),
                    0,
                    s / 145,
                    scene.dark if color == scene.light else scene.light,
                    1,
                    cv2.LINE_AA,
                )
    side = round(scene.size * scene.scale)
    return cv2.resize(tile, (side, side), interpolation=cv2.INTER_LINEAR)


def render_scene(scene: Scene) -> Image:
    """Draw at native board resolution, scale, composite and perturb the canvas."""
    rng = np.random.default_rng(scene.seed)
    w, h = scene.canvas
    image = np.full((h, w, 3), scene.background, np.uint8)
    if scene.ui or scene.kind in ("panels", "rectangles", "text"):
        for i in range(32 if scene.kind != "text" else 110):
            a, b = int(rng.integers(w)), int(rng.integers(h))
            side = int(rng.integers(24, max(25, min(w, h) // 2)))
            color = tuple(map(int, rng.integers(32, 220, 3)))
            if scene.kind != "text":
                height = side if i % 4 == 0 or scene.kind == "panels" else 32
                cv2.rectangle(image, (a, b), (a + side, b + height), color, -1)
            cv2.putText(
                image,
                f"Panel {i}   00:15",
                (a, b + 20),
                0,
                0.5,
                (222, 222, 222),
                1,
                cv2.LINE_AA,
            )
    if scene.kind in ("grid", "spreadsheet", "stripes"):
        for y in range(0, h, 36):
            cv2.line(image, (0, y), (w, y), scene.light, 1)
            if scene.kind == "spreadsheet":
                cv2.putText(
                    image,
                    f"A{y}    42.00    173.0",
                    (20, y + 24),
                    0,
                    0.5,
                    scene.light,
                    1,
                )
        if scene.kind != "stripes":
            for x in range(0, w, 36 if scene.kind == "grid" else 110):
                cv2.line(image, (x, 0), (x, h), scene.light, 1)
    if scene.kind in ("board", "partial", "checker", "non8"):
        n = {"checker": 12, "non8": int(rng.choice([6, 7, 9, 10]))}.get(scene.kind, 8)
        tile = _pattern(scene, rng, n)
        x, y = scene.position
        side = len(tile)
        if scene.kind == "partial":
            x = -int(side * rng.uniform(0.12, 0.48))
        elif min(x, y) < 0 or x + side > w or y + side > h:
            raise ValueError("Board does not fit canvas")
        if scene.border:
            b = scene.border
            cv2.rectangle(
                image,
                (x - b, y - b),
                (x + side + b - 1, y + side + b - 1),
                (83, 68, 52),
                -1,
            )
        image[y : y + side, max(0, x) : x + side] = tile[:, max(0, -x) :]
    if scene.contrast != 1 or scene.brightness:
        lut = np.clip(np.arange(256) * scene.contrast + scene.brightness, 0, 255)
        image = cv2.LUT(image, lut.astype(np.uint8))
    if scene.noise:
        noise = rng.normal(0, scene.noise, (h, w)).astype(np.int16)
        for channel in range(3):
            image[:, :, channel] = np.clip(image[:, :, channel] + noise, 0, 255)
    return image


def random_scene(
    index: int, split: Literal["development", "heldout", "grid"], positive: bool
) -> Scene:
    """Independent deterministic scene streams, identical sampling policy."""
    seed = 4 * index + 2 * int(split == "heldout") + int(positive)
    if split == "grid":
        seed += 1_000_000
    rng = np.random.default_rng(seed)
    w, h = CANVASES[int(rng.integers(len(CANVASES)))]
    scale = float(rng.choice([1, 1, 1, 0.75, 1.1]))
    size = int(rng.uniform(100, min(w, h) * 0.99) / scale)
    side = round(size * scale)
    x, y = int(rng.integers(w - side + 1)), int(rng.integers(h - side + 1))
    light, dark = THEMES[int(rng.integers(len(THEMES)))]
    return Scene(
        seed,
        (w, h),
        (x, y),
        size,
        light,
        dark,
        (28, 32, 36) if rng.random() < 0.5 else (240, 240, 240),
        int(rng.choice([0, 0, 3, 8])),
        bool(rng.integers(2)),
        int(rng.choice([0, 2, 4, 8])) if positive else 0,
        int(rng.choice([0, 12, 24, 32, 40])) if positive else 0,
        float(rng.choice([0, 0, 0, 1.5, 4])),
        float(rng.uniform(-12, 12)),
        float(rng.uniform(0.8, 1.12)),
        scale,
        bool(rng.integers(2)),
        "board" if positive else NEGATIVES[index % len(NEGATIVES)],
    )
