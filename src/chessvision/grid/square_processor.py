"""Optional preprocessing. All results have independent writable storage."""

from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from chessvision.processing.image_converter import Image, validate

from .models import Grid, GridConfig

type Mode = Literal["bgr", "rgb", "gray", "normalized"]
type Layout = Literal["HWC", "CHW"]


def process(
    image: Image,
    config: GridConfig | None = None,
    *,
    mode: Mode = "normalized",
    layout: Layout = "HWC",
    resize: bool = True,
) -> NDArray:
    """Gray is HW or 1HW. Other modes use three channels."""
    validate(image, (3,))
    cfg = config or GridConfig()
    margin = cfg.inner_margin
    if 2 * margin >= min(image.shape[:2]):
        raise ValueError("Inner margin removes the whole image")
    if margin:
        image = image[margin:-margin, margin:-margin]
    if resize and image.shape[:2] != (cfg.size, cfg.size):
        interpolation = (
            cv2.INTER_AREA if cfg.size < min(image.shape[:2]) else cv2.INTER_LINEAR
        )
        image = cv2.resize(image, (cfg.size, cfg.size), interpolation=interpolation)
    elif mode == "bgr":
        image = image.copy()
    if mode == "gray":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif mode in ("rgb", "normalized"):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if mode == "normalized":
            image = image.astype(np.float32)
            image /= np.float32(255)
    elif mode != "bgr":
        raise ValueError("Invalid color mode")
    if layout == "CHW":
        return (
            image[None, :, :]
            if image.ndim == 2
            else np.ascontiguousarray(image.transpose(2, 0, 1))
        )
    if layout != "HWC":
        raise ValueError("Expected HWC or CHW layout")
    return image


def batch(grid: Grid, *, mode: Mode = "normalized", layout: Layout = "HWC") -> NDArray:
    """Return one contiguous batch in row-major visual order."""
    # Write straight into one output buffer. Avoid retaining 64 temporary
    # float images and copying them all again during stacking.
    size = grid.config.size
    if mode == "gray":
        shape = (size, size) if layout == "HWC" else (1, size, size)
    else:
        shape = (size, size, 3) if layout == "HWC" else (3, size, size)
    result = np.empty(
        (64, *shape), dtype=np.float32 if mode == "normalized" else np.uint8
    )
    conversion = "rgb" if mode == "normalized" else mode
    for i, square in enumerate(grid.squares):
        result[i] = process(square.image, grid.config, mode=conversion, layout=layout)
    if mode == "normalized":
        result /= np.float32(255)
    return result
