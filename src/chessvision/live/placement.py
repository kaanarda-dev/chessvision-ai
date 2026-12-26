"""Does a piece rest where the fixed theme always draws it?

The network also recognizes a piece that is held a little off its square. The
outline of a resting piece is known from the reviewed training squares, so an
outline at another place reveals a held piece. This is a doubt, not a repair.
"""

import numpy as np

from .confidence import INSET

TONE = 25.0  # Channel difference from the background, 0..255.
SLACK = 0.15  # Whole pixels cannot undo a box error exactly.
SHIFTS = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0)]


def outline(squares: np.ndarray, tone: float = TONE) -> np.ndarray:
    """Flat masks of everything unlike the background, without coordinates."""
    x = squares.astype(np.float32)
    a, b = INSET, 63 - INSET
    line = slice(a, b + 1)
    ring = np.concatenate(
        [x[:, a, line], x[:, b, line], x[:, line, a], x[:, line, b]], axis=1
    )
    background = np.median(ring, axis=1)[:, None, None]
    mask = np.abs(x - background).max(-1) > tone
    mask[:, :16, :12] = False
    mask[:, 50:, 50:] = False
    return mask


class Placement:
    """Known outlines per class. overlap() is intersection over union."""

    def __init__(self, squares: np.ndarray, labels):
        labels = np.asarray(labels)
        used = labels > 0
        self.labels = labels[used]
        self.shapes = self._flat(outline(np.asarray(squares)[used]))
        self.area = self.shapes.sum(1)

    @staticmethod
    def _flat(masks: np.ndarray) -> np.ndarray:
        return masks.reshape(len(masks), -1).astype(np.float32)

    def _best(self, masks: np.ndarray, ids: np.ndarray) -> np.ndarray:
        flat = self._flat(masks)
        both = flat @ self.shapes.T
        union = flat.sum(1)[:, None] + self.area - both
        share = both / np.maximum(union, 1)
        # A class without a reference cannot be judged.
        share = np.where(ids[:, None] == self.labels, share, -1).max(1)
        return np.where(share < 0, 1.0, share)

    def overlap(
        self, squares: np.ndarray, ids: np.ndarray, enough: float
    ) -> np.ndarray:
        """Best overlap per square. Empty squares give 1.

        A small box error moves all pieces together. The one common shift that
        fits the whole board best is therefore removed first.
        """
        out, occupied = np.ones(64), np.flatnonzero(ids)
        if not occupied.size:
            return out
        kinds, masks = np.asarray(ids)[occupied], outline(squares[occupied])
        best = self._best(masks, kinds)
        if (best < enough).any():
            fits = [(float(np.median(best)), best, 0.0)]
            for shift in SHIFTS:
                moved = self._best(np.roll(masks, shift, (1, 2)), kinds)
                fits.append((float(np.median(moved)) - 0.02, moved, SLACK))
            _, best, slack = max(fits, key=lambda f: f[0])
            best = np.minimum(best + slack, 1)
        out[occupied] = best
        return out
