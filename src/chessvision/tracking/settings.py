"""The tracking section of config.yaml."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrackingSettings:
    enabled: bool = True
    recovery: bool = True  # Search two missed half moves and branches.
    max_candidates: int = 20_000  # Applied moves per recovery search.
    max_search_ms: int = 50
    grace_ms: int = 800  # An unexplained board may still be an animation.
    queue: int = 64  # Waiting positions. The oldest is dropped when full.
    moved_ms: int = 900  # How long MOVE_DETECTED is shown.

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.recovery) is not bool:
            raise ValueError("tracking.enabled and recovery must be booleans")
        for name, low, high in (
            ("max_candidates", 1, 1_000_000),
            ("max_search_ms", 1, 5_000),
            ("grace_ms", 0, 60_000),
            ("queue", 1, 10_000),
            ("moved_ms", 0, 60_000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"tracking.{name} must be an integer in {low}..{high}")


def load_settings(path: Path = Path("config.yaml")) -> TrackingSettings:
    if not path.is_file():
        return TrackingSettings()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Cannot load {path}: {exc}") from exc
    raw = raw.get("tracking", {})
    names = {f.name for f in fields(TrackingSettings)}
    if not isinstance(raw, dict) or set(raw) - names:
        raise ValueError("Unknown or malformed tracking settings")
    return TrackingSettings(**raw)
