"""YAML validation and logging."""

import json
import logging

import pytest
import yaml

from chessvision.capture.monitor_manager import Region
from chessvision.core.config import load_config
from chessvision.core.logger import configure_logging


def test_config(settings):
    assert settings.show_hud and not settings.grayscale
    assert settings.directory == settings.root / "data" / "screenshots"
    assert settings.target_fps == 30 and settings.monitor == 1
    path = settings.root / "config.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["capture"].update(mode="region", region=[-4, 0, 2, 2])
    path.write_text(yaml.safe_dump(doc))
    overridden = load_config(path, monitor=2, fps=60)
    assert overridden.target_fps == 60 and overridden.monitor == 2
    assert overridden.region == Region(-4, 0, 2, 2)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("capture", "target_fps", False),
        ("capture", "monitor", 0),
        ("capture", "mode", "foo"),
        ("capture", "mode", "region"),
        ("capture", "region", [1, 2, 3, 4]),
        ("preview", "width", -2),
        ("preview", "height", 9000),
        ("preview", "show_hud", 1),
        ("preview", "grayscale", "yes"),
        ("logging", "level", "BAD"),
        ("application", "version", "1.0"),
        ("application", "name", ""),
        ("performance", "rolling_window", 0),
        ("screenshots", "directory", " "),
        ("capture", "typo", 12),
    ],
)
def test_invalid(settings, section, key, value):
    path = settings.root / "config.yaml"
    doc = yaml.safe_load(path.read_text())
    doc[section][key] = value
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError):
        load_config(path)


def test_missing_or_bad_file(tmp_path):
    path = tmp_path / "config.yaml"
    with pytest.raises(ValueError, match="Cannot load"):
        load_config(path)
    for value in ("", "[]", "a: ["):
        path.write_text(value)
        with pytest.raises(ValueError):
            load_config(path)


def test_logging(tmp_path):
    configure_logging("DEBUG", tmp_path)
    configure_logging("INFO", tmp_path)
    logger = logging.getLogger("chessvision")
    logger.info("ready")
    entry = json.loads((tmp_path / "chessvision.log").read_text())
    assert entry["message"] == "ready" and entry["level"] == "INFO"
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
