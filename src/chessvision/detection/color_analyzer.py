"""Estimate two unknown background colors from off-center samples."""

import numpy as np

from chessvision.processing.image_converter import Image

from .models import Box

PARITY = np.indices((8, 8)).sum(axis=0) % 2
OFFSETS = np.array([0.12, 0.21, 0.79, 0.88])
SAMPLES = (np.arange(8)[:, None] + OFFSETS) / 8


def analyze(frame: Image, box: Box) -> tuple[float, float, float]:
    """Return alternating match, contrast and evidence against grid continuation."""
    x, y, w, h = box
    xs = (x + w * SAMPLES).astype(int)
    ys = (y + h * SAMPLES).astype(int)
    pixels = frame[ys[:, None, :, None], xs[None, :, None, :]]
    cells = np.median(pixels.reshape(8, 8, 16, 3), axis=2)
    colors = np.median(
        cells.reshape(64, 3)[np.argsort(PARITY.ravel())].reshape(2, 32, 3), axis=1
    )
    contrast = float(np.max(np.abs(colors[1] - colors[0])))
    if contrast < 5:
        return 0.0, contrast, 0.0
    tolerance = max(4, 0.32 * contrast)
    expected = colors[PARITY]
    error = np.max(np.abs(cells - expected), axis=2)
    matches = (error <= tolerance) & (
        error < np.max(np.abs(cells - colors[1 - PARITY]), axis=2)
    )
    alternating = float(matches.mean())
    # Reject an 8x8 sub-window that continues as the same checker outside.
    continuation = 0.0
    for pos, limit, indices, parity, vertical in (
        (x - round(w / 32), frame.shape[1], ys, 1, True),
        (x + w + round(w / 32), frame.shape[1], ys, 0, True),
        (y - round(h / 32), frame.shape[0], xs, 1, False),
        (y + h + round(h / 32), frame.shape[0], xs, 0, False),
    ):
        if 0 <= pos < limit:
            strip = frame[indices, pos] if vertical else frame[pos, indices]
            values = np.median(strip, axis=1)
            reference = colors[(np.arange(8) + parity) % 2]
            rate = (np.max(np.abs(values - reference), axis=1) <= tolerance).mean()
            continuation = max(continuation, float(rate))
    perimeter = min(
        matches[0].sum(), matches[-1].sum(), matches[:, 0].sum(), matches[:, -1].sum()
    )
    return alternating, contrast, min(1.0, 2 * (1 - continuation), float(perimeter) / 5)
