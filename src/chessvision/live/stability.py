"""Which squares changed on screen since the last analyzed picture."""

import cv2
import numpy as np

from chessvision.processing.image_converter import Image


def changed_share(before: Image, after: Image, tone: float) -> np.ndarray:
    """Share of clearly changed pixels per square, in visual order."""
    if before.shape != after.shape:
        return np.ones(64)
    blue, green, red = cv2.split(cv2.absdiff(before, after))
    largest = cv2.max(cv2.max(blue, green), red)
    mask = (largest > tone).astype(np.float32)
    # Area averaging handles boards whose side is not a multiple of eight.
    return cv2.resize(mask, (8, 8), interpolation=cv2.INTER_AREA).ravel()
