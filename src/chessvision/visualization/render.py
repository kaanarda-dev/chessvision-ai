"""OpenCV drawing helpers. Only display buffers are modified."""

import cv2
import numpy as np

from chessvision import __version__
from chessvision.capture.monitor_manager import Region
from chessvision.core.performance import Performance
from chessvision.processing.image_converter import Image, bgr_to_gray, resize

INK = (32, 24, 18)
PANEL = (49, 39, 29)
WHITE = (246, 245, 235)
MINT = (172, 225, 99)
MUTED = (188, 172, 150)


def label(
    image: Image,
    text: str,
    x: int,
    y: int,
    size: float = 0.5,
    color: tuple[int, int, int] = WHITE,
    weight: int = 1,
) -> None:
    cv2.putText(
        image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA
    )


def ready(
    width: int,
    height: int,
    monitor: int,
    area: Region,
    fps: int,
    gray: bool,
    hud: bool,
    detection: bool = False,
    grid: bool = False,
    orientation: str = "white",
) -> Image:
    """Render a synthetic start screen without accessing the desktop."""
    card = np.full((540, 960, 3), INK, np.uint8)
    for i in range(3):
        for j in range(3):
            x, y = 55 + i * 11, 41 + j * 11
            cv2.rectangle(
                card, (x, y), (x + 8, y + 8), MINT if (i + j) % 2 == 0 else PANEL, -1
            )
    label(card, "ChessVision AI", 104, 66, 0.74, WHITE, 2)
    label(card, f"VISION MONITOR   /   v{__version__}", 648, 63, 0.55, MUTED)
    cv2.line(card, (55, 105), (905, 105), PANEL, 2)
    cv2.circle(card, (62, 156), 6, MINT, -1, cv2.LINE_AA)
    label(card, "READY   /   CAPTURE OFF", 82, 162, 0.54, MINT)
    label(
        card, "DETECTION   /   " + ("ON" if detection else "OFF"), 655, 162, 0.54, MINT
    )
    label(card, "Press SPACE to start", 52, 238, 1.52, WHITE, 3)
    label(
        card,
        f"Grid {'ON' if grid else 'OFF'}   /   {orientation.title()} bottom"
        "     I  Grid     O  Flip     C  Labels",
        55,
        283,
        0.64,
        MUTED,
    )
    cv2.rectangle(card, (55, 335), (905, 429), PANEL, -1)
    columns = [
        (80, "MONITOR", str(monitor)),
        (230, "SOURCE", f"{area.width} x {area.height}"),
        (480, "TARGET", f"{fps} FPS"),
        (658, "MODE", "Gray" if gray else "BGR"),
        (805, "HUD", "On" if hud else "Off"),
    ]
    for x, title, value in columns:
        label(card, title, x, 366, 0.44, MINT)
        label(card, value, x, 405, 0.72)
    label(
        card,
        "D   Detection      P   Inspector      J   All squares      E   Export",
        55,
        490,
        0.55,
        MUTED,
    )
    label(card, "Q   Quit", 816, 490, 0.55, MUTED)
    return resize(card, width, height, keep_aspect=True)


def prepare(frame: Image, width: int, height: int, gray: bool) -> Image:
    """Make an independent preview with a color drawing surface."""
    image = resize(frame, width, height, keep_aspect=True)
    if gray:
        return cv2.cvtColor(bgr_to_gray(image), cv2.COLOR_GRAY2BGR)
    return image


def draw_hud(
    image: Image, stats: Performance, monitor: int, area: Region, gray: bool
) -> None:
    h, w = image.shape[:2]
    lines = [
        f"CHESSVISION  {__version__}    M{monitor}    {'GRAY' if gray else 'BGR'}",
        f"{area.width}x{area.height}  >  {w}x{h}",
        f"FPS {stats.fps:5.1f}    AVG {stats.average_fps:5.1f}",
        f"Capture {stats.capture_ms:.1f} ms    Process {stats.processing_ms:.1f} ms",
        f"CPU {stats.cpu:.0f}%    RAM {stats.memory_mib:.1f} MiB",
    ]
    scale = min(1.0, w / 350, h / 150)
    cv2.rectangle(image, (0, 0), (int(345 * scale), int(143 * scale)), INK, -1)
    for i, line in enumerate(lines):
        label(
            image,
            line,
            int(13 * scale),
            int((24 + 26 * i) * scale),
            0.49 * scale,
            MINT if i == 0 else WHITE,
        )


def banner(image: Image, message: str) -> None:
    """Display transient notices even when the HUD is disabled."""
    h, w = image.shape[:2]
    size = min(0.55, w / (max(1, len(message)) * 22))
    cv2.rectangle(image, (0, h - 36), (w, h), INK, -1)
    label(image, message, 8, h - 12, size, MINT)
