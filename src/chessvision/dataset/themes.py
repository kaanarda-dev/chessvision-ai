"""Ten board palettes with distinct surface families, in BGR order."""

import cv2
import numpy as np

from chessvision.processing.image_converter import Image

THEMES = {
    "garden": ((204, 232, 234), (83, 137, 105), "flat"),
    "harbor": ((232, 211, 187), (137, 87, 52), "flat"),
    "walnut": ((169, 212, 244), (53, 91, 144), "grain"),
    "birch": ((190, 224, 244), (96, 156, 190), "grain"),
    "midnight": ((133, 108, 91), (67, 47, 36), "slate"),
    "graphite": ((151, 148, 145), (66, 65, 64), "slate"),
    "orchid": ((234, 209, 229), (133, 76, 131), "vein"),
    "glacier": ((238, 231, 204), (169, 143, 57), "vein"),
    "terracotta": ((189, 222, 248), (75, 97, 180), "linen"),
    "lagoon": ((207, 241, 226), (107, 123, 29), "linen"),
}


def surface(name: str, side: int, seed: int) -> Image:
    """Continuous material across the board, independent of piece placement."""
    light, dark, material = THEMES[name]
    checker = np.array([[light, dark], [dark, light]], np.uint8)
    board = cv2.resize(
        np.tile(checker, (4, 4, 1)), (side, side), interpolation=cv2.INTER_NEAREST
    )
    if material == "flat":
        return board
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:384, :384].astype(np.float32)
    field = cv2.resize(
        rng.uniform(-1, 1, (14, 14)).astype(np.float32),
        (384, 384),
        interpolation=cv2.INTER_CUBIC,
    )
    if material == "grain":
        wave = 0.6 * y + 5 * np.sin(0.021 * x + field) + 2 * field
        texture = 7 * np.sin(wave) + 5 * np.sin(wave * 0.45) + 7 * field
    elif material == "slate":
        texture = 16 * field + 6 * np.cos(x * 0.14 + y * 0.18 + field)
    elif material == "vein":
        texture = 8 * field + 17 * np.exp(
            -abs(np.sin(0.065 * x + 0.09 * y + 3 * field)) * 9
        )
    else:
        texture = 6 * (np.sin(x * 1.3) + np.sin(y * 1.3)) + 12 * field
    delta = cv2.resize(texture, (side, side), interpolation=cv2.INTER_LINEAR)
    return cv2.add(board, cv2.merge([delta] * 3), dtype=cv2.CV_8U)
