"""Strict YAML configuration, also used for command-line overrides."""

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from chessvision import __version__
from chessvision.capture.monitor_manager import Region
from chessvision.detection.models import DetectionConfig
from chessvision.grid.models import GridConfig


@dataclass(frozen=True)
class Config:
    name: str
    monitor: int
    target_fps: int
    region: Region | None
    width: int
    height: int
    show_hud: bool
    grayscale: bool
    level: str
    directory: Path
    rolling_window: int
    root: Path
    detection: DetectionConfig
    grid: GridConfig


def integer(value: object, field: str, upper: int | None = None) -> int:
    """Check numeric settings without accepting booleans as integers."""
    if type(value) is not int or value < 1 or (upper and value > upper):
        limit = f"between 1 and {upper}" if upper else "of at least 1"
        raise ValueError(f"{field} must be an integer {limit}")
    return value


def load_config(
    path: Path, *, monitor: int | None = None, fps: int | None = None
) -> Config:
    """Resolve paths relative to the YAML file and fail on unknown settings."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot load {path}: {exc}") from exc
    schema = {
        "application": {"name", "version"},
        "capture": {"monitor", "target_fps", "mode", "region"},
        "preview": {"width", "height", "show_hud", "grayscale"},
        "logging": {"level"},
        "screenshots": {"directory"},
        "performance": {"rolling_window"},
    }
    if isinstance(raw, dict):
        detection = DetectionConfig.from_mapping(raw.pop("detection", {}))
        grid = GridConfig.from_mapping(raw.pop("grid", {}))
        raw.pop("live", None)  # Checked by chessvision.live.models.
        raw.pop("tracking", None)  # Checked by chessvision.tracking.settings.
        raw.pop("engine", None)  # Checked by chessvision.engine.engine_config.
    if not isinstance(raw, dict) or set(raw) != set(schema):
        raise ValueError(f"Expected configuration sections: {', '.join(schema)}")
    for section, keys in schema.items():
        values = raw[section]
        optional = {"region"} if section == "capture" else set()
        if (
            not isinstance(values, dict)
            or set(values) - keys
            or keys - optional - set(values)
        ):
            raise ValueError(f"Invalid {section} settings, expected {sorted(keys)}")
    app, cap, preview = raw["application"], raw["capture"], raw["preview"]
    if not isinstance(app["name"], str) or not app["name"].strip():
        raise ValueError("application.name must be a nonempty string")
    if app["version"] != __version__:
        raise ValueError(f"application.version must match {__version__}")
    mode, values = cap["mode"], cap.get("region")
    region = None
    if mode == "region":
        if not isinstance(values, list) or len(values) != 4:
            raise ValueError("capture.region requires [left, top, width, height]")
        region = Region(*values)
    elif mode != "full" or values is not None:
        raise ValueError("Use capture.mode full with null region or region with bounds")
    for key in ("show_hud", "grayscale"):
        if type(preview[key]) is not bool:
            raise ValueError(f"preview.{key} must be true or false")
    level = raw["logging"]["level"]
    if not isinstance(level, str) or level not in logging.getLevelNamesMapping():
        raise ValueError("Invalid logging.level")
    directory = raw["screenshots"]["directory"]
    if not isinstance(directory, str) or not directory.strip() or "\0" in directory:
        raise ValueError("Invalid screenshots.directory")
    root = path.resolve().parent
    return Config(
        name=app["name"].strip(),
        monitor=integer(
            cap["monitor"] if monitor is None else monitor, "capture.monitor"
        ),
        target_fps=integer(
            cap["target_fps"] if fps is None else fps, "capture.target_fps", 1000
        ),
        region=region,
        width=integer(preview["width"], "preview.width", 8192),
        height=integer(preview["height"], "preview.height", 8192),
        show_hud=preview["show_hud"],
        grayscale=preview["grayscale"],
        level=level,
        directory=root / directory,
        rolling_window=integer(
            raw["performance"]["rolling_window"], "performance.rolling_window", 100000
        ),
        root=root,
        detection=detection,
        grid=grid,
    )
