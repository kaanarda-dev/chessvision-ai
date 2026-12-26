"""Measure two-axis contrast exactly where the 7+7 internal lines should be."""

import numpy as np

from chessvision.processing.image_converter import Image

from .color_analyzer import analyze
from .models import Box, DetectionConfig

ACROSS = (np.arange(8)[:, None] + np.array([0.13, 0.28, 0.72, 0.87])).ravel() / 8


def _fit(image: Image, origin: int, width: int) -> tuple[int, int]:
    """Refit seven internal peaks locally, ignoring isolated piece edges."""
    centers = origin + np.rint(np.arange(1, 8) * width / 8).astype(int)
    radius = max(2, round(width / 48))
    offsets = np.arange(-radius, radius + 1)
    x = centers[:, None, None] + offsets[None, :, None]
    y = (ACROSS * len(image)).astype(int)
    delta = np.abs(image[y, x].astype(np.int16) - image[y, x - 1])
    strengths = np.minimum(delta.max(axis=3), 20).mean(axis=2)
    peaks = centers + offsets[np.argmax(strengths - abs(offsets) * 0.35, axis=1)]
    spacing = peaks @ np.arange(-3, 4) / 28
    start = max(0, round(float(peaks.mean() - 4 * spacing)))
    end = min(image.shape[1], round(float(peaks.mean() + 4 * spacing)))
    return start, end - start


def refine(frame: Image, box: Box) -> Box:
    x, y, w, h = box
    left, bw = _fit(frame[y : y + h], x, w)
    top, bh = _fit(frame[:, x : x + w].transpose(1, 0, 2), y, h)
    return left, top, bw, bh


def _axis(image: Image, contrast: float) -> tuple[float, float]:
    h, w = image.shape[:2]
    pos = np.rint(np.arange(1, 8) * w / 8).astype(int)[:, None]
    radius = max(2, round(w / 256))
    rows = (ACROSS * h).astype(int)
    a = image[rows, pos - radius].astype(np.int16)
    b = image[rows, pos + radius - 1]
    inner = image[rows, pos + max(radius, round(w / 48))]
    jump = np.max(np.abs(a - b), axis=2)
    baseline = np.max(np.abs(b.astype(np.int16) - inner), axis=2)
    support = (jump > np.maximum(contrast * 0.38, baseline * 1.2)).mean(axis=1)
    return float(support.mean()), float((support >= 0.45).mean())


def measure(frame: Image, box: Box, cfg: DetectionConfig) -> dict[str, float]:
    x, y, w, h = box
    alternating, contrast, boundary = analyze(frame, box)
    region = frame[y : y + h, x : x + w]
    gx, px = _axis(region, contrast)
    gy, py = _axis(region.transpose(1, 0, 2), contrast)
    return dict(
        shape=max(0.0, 1 - abs(w - h) / (max(w, h) * cfg.aspect_tolerance)),
        alternating=alternating,
        grid=(gx + gy) / 2,
        periodicity=min(px, py),
        boundary=boundary,
        horizontal=gy,
        vertical=gx,
    )
