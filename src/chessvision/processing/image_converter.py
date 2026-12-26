"""Image operations on uint8 arrays. Returned images never alias the input."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def validate(image: Image, channels: tuple[int, ...] = (1, 3, 4)) -> None:
    """Accept HxW gray or HxWxC color images with nonzero dimensions."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.size == 0
        or image.ndim not in (2, 3)
    ):
        raise ValueError("Expected a non-empty 2D or 3D uint8 image")
    count = 1 if image.ndim == 2 else image.shape[2]
    if count not in channels or (image.ndim == 3 and count == 1):
        raise ValueError(f"Expected channels {channels}, grayscale must be 2D")


def bgra_to_bgr(image: Image) -> Image:
    """Discard alpha or padding from an MSS frame."""
    validate(image, (4,))
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)


def bgr_to_rgb(image: Image) -> Image:
    """Swap blue and red for RGB consumers."""
    validate(image, (3,))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def bgr_to_gray(image: Image) -> Image:
    """Compute a single luminance channel using OpenCV weights."""
    validate(image, (3,))
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize(
    image: Image, width: int, height: int, *, keep_aspect: bool = False
) -> Image:
    """Resize to exact dimensions or fit inside a bounding box."""
    validate(image)
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("Width and height must be positive integers")
    h, w = image.shape[:2]
    if keep_aspect:
        scale = min(width / w, height / h)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
    if (w, h) == (width, height):
        return image.copy()
    method = cv2.INTER_AREA if width < w and height < h else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=method)


def crop(image: Image, x: int, y: int, width: int, height: int) -> Image:
    """Return an independent crop in image-local coordinates."""
    validate(image)
    if (
        any(type(n) is not int for n in (x, y, width, height))
        or min(x, y) < 0
        or min(width, height) < 1
        or x + width > image.shape[1]
        or y + height > image.shape[0]
    ):
        raise ValueError("Invalid crop rectangle for image bounds")
    return image[y : y + height, x : x + width].copy()


@dataclass(frozen=True)
class ImageMetadata:
    width: int
    height: int
    channels: int
    dtype: str
    shape: tuple[int, ...]
    size_bytes: int
    minimum: int
    maximum: int


def metadata(image: Image) -> ImageMetadata:
    """Summarize the logical image payload, excluding Python object overhead."""
    validate(image)
    height, width = image.shape[:2]
    return ImageMetadata(
        width,
        height,
        1 if image.ndim == 2 else image.shape[2],
        str(image.dtype),
        image.shape,
        image.nbytes,
        int(image.min()),
        int(image.max()),
    )
