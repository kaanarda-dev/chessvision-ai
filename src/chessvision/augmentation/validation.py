"""Numerical safeguards, not a semantic classifier."""

import cv2
import numpy as np


def check_rgb(image):
    if (
        not isinstance(image, np.ndarray)
        or image.shape != (64, 64, 3)
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected RGB uint8 [64,64,3]")
    # uint8 guarantees finite integer values in [0,255].


def clipped(image):
    return float(np.count_nonzero((image == 0) | (image == 255)) / image.size)


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def reason(original, out, class_id, mask, retention):
    check_rgb(out)
    if clipped(out) - clipped(original) > 0.10:
        return "clipping"
    if class_id:
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        ref = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        if gray.std() < max(3, ref.std() * 0.45):
            return "blank or lost contrast"
        if sharpness(gray) < sharpness(ref) * 0.035:
            return "blur"
        if retention is not None and retention < 0.995:
            return "foreground loss"
        if mask is not None:
            if any(
                edge.max() > 80 for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])
            ):
                return "foreground at edge"
            area = gray[mask > 230]
            if not area.size:
                return "missing foreground"
            if (class_id <= 6 and np.percentile(area, 85) < 150) or (
                class_id > 6 and np.percentile(area, 15) > 115
            ):
                return "piece tone"
    return None
