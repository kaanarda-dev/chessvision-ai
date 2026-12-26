"""Single degradation primitives. OpenCV JPEG uses BGR buffers."""

import cv2
import numpy as np


def degrade(image, op, value, rng):
    if op == "blur":
        return cv2.GaussianBlur(image, (3, 3), value)
    if op == "noise":
        noisy = image.astype(np.float32) + rng.normal(0, value, image.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    if op == "jpeg":
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, value],
        )
        if not ok:
            raise ValueError("JPEG encode failed")
        return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if op != "resolution":
        raise ValueError("Unknown degradation")
    n, method = value
    small = cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA)
    mode = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}[method]
    return cv2.resize(small, (64, 64), interpolation=mode)
