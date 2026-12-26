"""Geometry in physical desktop pixels. Monitor indices are one-based."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import asdict, dataclass

import mss


@dataclass(frozen=True)
class Region:
    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in asdict(self).values()):
            raise ValueError("Region coordinates and sizes must be integers")
        if self.width < 1 or self.height < 1:
            raise ValueError("Region dimensions must be positive")

    def contains(self, other: Region) -> bool:
        return (
            self.left <= other.left
            and self.top <= other.top
            and other.left + other.width <= self.left + self.width
            and other.top + other.height <= self.top + self.height
        )


@dataclass(frozen=True)
class Monitor:
    index: int
    bounds: Region
    primary: bool
    name: str = ""
    unique_id: str | None = None

    def __str__(self) -> str:
        b = self.bounds
        label = " (primary)" if self.primary else ""
        return (
            f"Monitor {self.index}{label}: {b.width}x{b.height} "
            f"at ({b.left}, {b.top}) {self.name}"
        ).rstrip()


def enable_dpi_awareness() -> None:
    """Request per-monitor V2 before creating windows. MSS also sets DPI."""
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            pass


def list_monitors() -> tuple[Monitor, ...]:
    """Read a fresh layout without grabbing pixels or reusing MSS's cache."""
    with mss.MSS() as device:
        result = []
        for index, item in enumerate(device.monitors[1:], 1):
            bounds = Region(*(item[k] for k in ("left", "top", "width", "height")))
            primary = item.get("is_primary", (bounds.left, bounds.top) == (0, 0))
            result.append(
                Monitor(
                    index, bounds, primary, item.get("name", ""), item.get("unique_id")
                )
            )
    return tuple(result)


def select_monitor(monitors: tuple[Monitor, ...], index: int) -> Monitor:
    """Reject the virtual desktop (index 0) and unavailable monitors."""
    if type(index) is not int or not 1 <= index <= len(monitors):
        raise ValueError(f"Monitor {index} unavailable ({len(monitors)} detected)")
    return monitors[index - 1]
