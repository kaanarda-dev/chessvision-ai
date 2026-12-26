"""Combine all pose changes in one interpolation with an estimated border."""

import cv2
import numpy as np


def warp(image, mask, dx=0, dy=0, scale=1.0, rotation=0.0):
    matrix = cv2.getRotationMatrix2D((31.5, 31.5), rotation, scale)
    matrix[:, 2] += (dx, dy)
    rim = np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))
    color = tuple(map(int, np.median(rim, axis=0)))
    moved = cv2.warpAffine(
        image,
        matrix,
        (64, 64),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=color,
    )
    if mask is None:
        return moved, None, None
    shifted = cv2.warpAffine(mask, matrix, (64, 64), flags=cv2.INTER_LINEAR)
    area = float(mask.sum())
    retention = min(1.0, float(shifted.sum()) / (area * scale**2)) if area else None
    return moved, shifted, retention
