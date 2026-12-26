"""Bounded local JSON logs and concise console messages."""

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": self.formatTime(record),
                "level": record.levelname,
                "source": record.name,
                "message": record.getMessage(),
            },
            ensure_ascii=False,
        )


def configure_logging(level: str, directory: Path) -> None:
    """Set up the application logger without changing the root logger."""
    directory.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("chessvision")
    log.setLevel(level)
    log.propagate = False
    for handler in log.handlers[:]:
        log.removeHandler(handler)
        handler.close()
    file = RotatingFileHandler(
        directory / "chessvision.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file.setFormatter(JsonFormatter())
    log.addHandler(file)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    log.addHandler(console)
