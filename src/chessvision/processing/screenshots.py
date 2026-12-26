"""User-initiated lossless storage."""

from datetime import datetime
from itertools import count
from pathlib import Path

import cv2

from .image_converter import Image, validate


def save_png(frame: Image, directory: Path, *, board: bool = False) -> Path:
    """Encode the original BGR frame and reserve a new name exclusively."""
    validate(frame, (3,))
    ok, data = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("PNG encoding failed")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = ("board_" if board else "capture_") + datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    for index in count():
        suffix = f"_{index}" if index else ""
        path = directory / f"{stamp}{suffix}.png"
        try:
            stream = path.open("xb")
        except FileExistsError:
            continue
        try:
            with stream:
                stream.write(data)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path
