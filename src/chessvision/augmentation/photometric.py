"""RGB, float intermediates, one bounded operation at a time."""

import cv2
import numpy as np


def adjust(image, op, value):
    x = image.astype(np.float32) / 255
    if op == "brightness":
        x *= value
    elif op == "contrast":
        center = float(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).mean())
        x = (x - center) * value + center
    elif op == "gamma":
        x = np.power(x, value)
    elif op in ("hue", "saturation"):
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        if op == "hue":
            hsv[:, :, 0] = (hsv[:, :, 0] + value) % 360
        else:
            hsv[:, :, 1] = np.minimum(hsv[:, :, 1] * value, 1)
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    else:
        raise ValueError("Unknown color operation")
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)


def highlight(image, mask, tint, amount):
    # Only pure background pixels. Leave even antialiased edge pixels alone.
    out = image.copy()
    area = mask == 0
    out[area] = np.rint(image[area] * (1 - amount) + np.array(tint) * amount)
    return out
