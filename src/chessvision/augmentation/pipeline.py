"""Deterministic augmentation, with an explicit train-only boundary."""

import cv2
import numpy as np

from chessvision.dataset.classes import category

from .models import Config, Result
from .reproducibility import derive
from .transforms import compose
from .validation import check_rgb, reason


def augment(
    image: np.ndarray,
    class_id: int,
    sample_id: str,
    split: str,
    *,
    version: str,
    seed: int = 42,
    epoch: int = 0,
    view: int = 0,
    config: Config | None = None,
    mask: np.ndarray | None = None,
    held_out: bool = False,
    real: bool = False,
) -> Result:
    """Input channel order is RGB. A mask must come from the trusted renderer."""
    check_rgb(image)
    if type(class_id) is not int:
        raise ValueError("Expected integer class ID")
    category(class_id)
    if split not in ("train", "validation", "test", "real", "held_out"):
        raise ValueError("Unknown split")
    key = derive(seed, version, sample_id, epoch, view)
    if split != "train" or held_out or real:
        return Result(image.copy(), class_id, key, status="protected")
    cfg = config or Config()
    if mask is not None and (
        mask.shape != (64, 64)
        or mask.dtype != np.uint8
        or bool(mask.any()) != bool(class_id)
    ):
        raise ValueError("Invalid foreground mask")
    if class_id and image.std() < 1:
        raise ValueError("Blank input with occupied label")
    rng = np.random.default_rng(key)
    if cfg.name == "none" or rng.random() < cfg.unchanged:
        return Result(image.copy(), class_id, key)
    failures = []
    for _ in range(cfg.retries + 1):
        try:
            out, ops, moved, ratio, skipped = compose(image, mask, cfg, rng)
            failure = reason(image, out, class_id, moved, ratio)
        except (cv2.error, ValueError, FloatingPointError) as exc:
            failure = str(exc) or "transform failed"
        if failure:
            failures.append(failure)
            continue
        status = "unchanged" if np.array_equal(image, out) else "augmented"
        return Result(out, class_id, key, ops, failures, status, ratio, skipped)
    return Result(image.copy(), class_id, key, rejected=failures, status="fallback")
