"""Known pixel values, shapes and image ownership."""

import numpy as np
import pytest

from chessvision.processing.image_converter import (
    bgr_to_gray,
    bgr_to_rgb,
    bgra_to_bgr,
    crop,
    metadata,
    resize,
)


def test_conversions():
    bgra = np.array([[[255, 0, 0, 1], [0, 255, 0, 2], [0, 0, 255, 3]]], np.uint8)
    frame = bgra_to_bgr(bgra)
    assert frame.tolist() == [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]]
    assert bgr_to_rgb(frame).tolist() == [[[0, 0, 255], [0, 255, 0], [255, 0, 0]]]
    gray = bgr_to_gray(frame)
    assert gray.tolist() == [[29, 150, 76]]
    assert metadata(gray).channels == 1
    frame.fill(0)
    assert bgra.max() == 255


def test_metadata_and_crops():
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    info = metadata(frame)
    assert (info.width, info.height, info.channels) == (5, 4, 3)
    assert info.shape == frame.shape and info.dtype == "uint8"
    assert (info.size_bytes, info.minimum, info.maximum) == (60, 0, 59)
    part = crop(frame, 2, 1, 3, 3)
    np.testing.assert_array_equal(part, frame[1:, 2:])
    part.fill(0)
    assert frame.max() == 59


def test_resize():
    a = np.zeros((6, 12, 3), np.uint8)
    assert resize(a, 6, 6).shape == (6, 6, 3)
    assert resize(a, 6, 6, keep_aspect=True).shape == (3, 6, 3)
    assert resize(a, 40, 12, keep_aspect=True).shape == (12, 24, 3)
    assert not np.shares_memory(a, resize(a, 12, 6))
    with pytest.raises(ValueError):
        resize(a, 1, 0)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.array([]),
        np.zeros((5, 5, 3)),
        np.zeros((1, 2, 1), np.uint8),
        np.zeros((2, 2), np.uint8),
        np.zeros((2, 2, 4), np.uint8),
        np.zeros((0, 1, 3), np.uint8),
    ],
)
def test_invalid_image(bad):
    with pytest.raises(ValueError):
        bgr_to_rgb(bad)


@pytest.mark.parametrize(
    "rect", [(-1, 0, 2, 2), (0, 0, 0, 1), (2, 1, 2, 2), (0, 0, 1, 4), (0, 0, 1.5, 1)]
)
def test_invalid_crop(rect):
    with pytest.raises(ValueError):
        crop(np.zeros((3, 3), np.uint8), *rect)
