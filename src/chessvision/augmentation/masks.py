"""Reconstruct the exact coverage map using the v1 asset and placement recipe."""

import cv2
import numpy as np

from chessvision.dataset.classes import category
from chessvision.dataset.piece_assets import scaled


def coverage(row: dict) -> np.ndarray:
    symbol = category(row["class_id"]).symbol
    side = row["resolution"] // 8
    mask = np.zeros((side, side), np.uint8)
    if symbol:
        size = round(side * row["scale"])
        alpha = scaled(symbol, row["style"], size)[:, :, 3].copy()
        x, y, w, h = cv2.boundingRect(alpha)
        a = round((side - size) / 2 + side * row["dx"]) + x
        b = round((side - size) / 2 + side * row["dy"]) + y
        mask[b : b + h, a : a + w] = alpha[y : y + h, x : x + w]
    return cv2.resize(mask, (64, 64), interpolation=cv2.INTER_AREA)
