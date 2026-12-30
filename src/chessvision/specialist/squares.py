"""Pixel measurements of single squares: background, silhouette and matte."""

from collections import defaultdict

import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.evaluation.real.annotation import board_labels
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.grid_validator import validate_grid

THRESHOLD = 24
OCCUPIED = 0.08
MARKED = 18.0


def cut(image: np.ndarray, box, orientation: str) -> list:
    """Unscaled squares of the unchanged Phase 3 extractor, in visual order."""
    grid = GridExtractor(GridConfig(orientation=orientation)).extract(image, tuple(box))
    validate_grid(grid)
    return list(grid.squares)


def tone(name: str) -> str:
    """Light or dark square from its coordinate. a1 is dark."""
    return "light" if (ord(name[0]) - 97 + int(name[1])) % 2 == 0 else "dark"


def background(square: np.ndarray) -> np.ndarray:
    """Median BGR of four corner patches. The outer two pixels are ignored."""
    n = max(2, min(square.shape[:2]) // 9)
    a, b = 2, 2 + n
    parts = [
        square[y, x].reshape(-1, 3)
        for y in (slice(a, b), slice(-b, -a))
        for x in (slice(a, b), slice(-b, -a))
    ]
    return np.median(np.concatenate(parts), 0)


def silhouette(square: np.ndarray, color=None) -> np.ndarray:
    """Filled outline of whatever differs from the flat background."""
    color = background(square) if color is None else color
    far = np.abs(square.astype(np.float32) - color).max(2) > THRESHOLD
    mask = far.astype(np.uint8)
    # Board edges and coordinate labels touch the rim, the piece does not.
    rim = max(2, round(min(mask.shape) * 0.04))
    mask[:rim] = mask[-rim:] = 0
    mask[:, :rim] = mask[:, -rim:] = 0
    shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    h, w = mask.shape
    for shape in shapes:
        x, y, a, b = cv2.boundingRect(shape)
        corner = (x + a < w * 0.28 or x > w * 0.72) and (
            y + b < h * 0.28 or y > h * 0.72
        )
        # Detached parts such as a crown cross stay. Labels sit in a corner.
        if cv2.contourArea(shape) >= 0.0004 * h * w and not corner:
            cv2.drawContours(out, [shape], -1, 1, -1)
    return out


def measure(square: np.ndarray) -> dict:
    """Numbers of one BGR square. Colors are reported as RGB."""
    color = background(square)
    mask = silhouette(square, color).astype(bool)
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rest = square[2:-2, 2:-2][~grown[2:-2, 2:-2]].astype(np.float64)
    result = dict(
        background_rgb=[round(float(v), 2) for v in color[::-1]],
        background_std=[round(float(v), 3) for v in rest.std(0)[::-1]]
        if len(rest)
        else None,
        coverage=round(float(mask.mean()), 4),
        foreground_rgb=None,
        foreground_std=None,
        box=None,
        center_offset=None,
        contrast=None,
    )
    if mask.mean() < OCCUPIED:
        return result
    front = square[mask].astype(np.float64)
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    luma = np.array((0.114, 0.587, 0.299))
    result.update(
        foreground_rgb=[round(float(v), 2) for v in front.mean(0)[::-1]],
        foreground_std=[round(float(v), 2) for v in front.std(0)[::-1]],
        box=[x, y, w, h],
        center_offset=[
            round(x + w / 2 - square.shape[1] / 2, 2),
            round(y + h / 2 - square.shape[0] / 2, 2),
        ],
        contrast=round(float(front.mean(0) @ luma - color @ luma), 2),
    )
    return result


def palette(squares) -> dict[str, np.ndarray]:
    """Typical BGR of both square colors. Highlights are a minority."""
    groups = defaultdict(list)
    for s in squares:
        groups[tone(s.algebraic)].append(background(s.image))
    return {k: np.median(v, 0) for k, v in groups.items()}


def highlighted(squares) -> list[str]:
    """Squares whose background is clearly not the usual color."""
    usual = palette(squares)
    return sorted(
        s.algebraic
        for s in squares
        if np.abs(background(s.image) - usual[tone(s.algebraic)]).max() > MARKED
    )


def suspicious(squares, labels: list[str]) -> dict[str, str]:
    """Cheap check of a human label against the pixels. It never relabels."""
    found, brightness = {}, {}
    for s, name in zip(squares, labels, strict=True):
        info = measure(s.image)
        seen = info["foreground_rgb"] is not None
        if seen != (name != "empty"):
            found[s.algebraic] = "piece visible" if seen else "looks empty"
        elif seen:
            brightness[s.algebraic] = (name[:5], float(np.mean(info["foreground_rgb"])))
    groups = {
        side: [v for k, v in brightness.values() if k == side]
        for side in ("white", "black")
    }
    if all(groups.values()):
        middle = sum(float(np.median(v)) for v in groups.values()) / 2
        for square, (side, value) in brightness.items():
            if (value > middle) != (side == "white"):
                found[square] = "wrong piece color"
    return found


def matte(light: np.ndarray, dark: np.ndarray) -> np.ndarray | None:
    """RGBA of a piece that is drawn on two known flat backgrounds.

    I = a F + (1 - a) B on both squares, so 1 - a = (I1 - I2) / (B1 - B2).
    Returns None when the two pictures do not follow this equation.
    """
    if light.shape != dark.shape:
        return None
    a, b = background(light), background(dark)
    base = a - b
    if np.abs(base).max() < 40:
        return None
    gap = light.astype(np.float64) - dark
    clear = (gap @ base) / (base @ base)
    alpha = 1 - clear.clip(0, 1)
    error = np.abs(gap - clear[..., None] * base)
    m = 3
    if np.percentile(error[m:-m, m:-m], 99) > 12:
        return None
    # Everything outside the piece is exactly transparent, labels included.
    near = cv2.dilate(
        silhouette(light, a) | silhouette(dark, b), np.ones((5, 5), np.uint8)
    )
    alpha *= near
    both = (light - (1 - alpha)[..., None] * a + dark - (1 - alpha)[..., None] * b) / 2
    front = np.divide(
        both, alpha[..., None], out=np.zeros_like(both), where=alpha[..., None] > 0.02
    )
    return np.dstack((front.clip(0, 255), 255 * alpha)).round().astype(np.uint8)


def place(rgba: np.ndarray, color) -> np.ndarray:
    """Draw a matte on one flat color. Channel order is kept."""
    alpha = rgba[..., 3:].astype(np.float32) / 255
    out = rgba[..., :3] * alpha + np.asarray(color, np.float32) * (1 - alpha)
    return out.round().clip(0, 255).astype(np.uint8)


def mattes(items) -> dict[str, np.ndarray]:
    """One matte per class from (class, tone, image) with a pair on both tones."""
    groups = defaultdict(list)
    for name, shade, image in items:
        if name != "empty":
            groups[name, shade].append(image)
    result = {}
    for item in CLASSES[1:]:
        for light in groups[item.name, "light"]:
            pair = next(
                (d for d in groups[item.name, "dark"] if d.shape == light.shape), None
            )
            found = None if pair is None else matte(light, pair)
            if found is not None:
                result[item.name] = found
                break
    return result


__all__ = [
    "background",
    "board_labels",
    "cut",
    "highlighted",
    "matte",
    "mattes",
    "measure",
    "palette",
    "place",
    "silhouette",
    "suspicious",
    "tone",
]
