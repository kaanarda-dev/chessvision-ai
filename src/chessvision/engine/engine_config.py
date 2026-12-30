"""The engine section of config.yaml and the search presets."""

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import yaml

MAX_LINES = 5  # More would not be readable in the window.
CUSTOM = "CUSTOM"
FIXED = {
    "QUICK": dict(time_ms=250),
    "BALANCED": dict(time_ms=1000),
    "DEEP": dict(time_ms=5000),
    "DEPTH 10": dict(depth=10),
    "DEPTH 15": dict(depth=15),
    "DEPTH 20": dict(depth=20),
    "DEPTH 25": dict(depth=25),
}
PRESETS = (*FIXED, CUSTOM)


def _whole(name: str, value: object, low: int, high: int, empty=False) -> None:
    if empty and value is None:
        return
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"engine.{name} must be an integer in {low}..{high}")


@dataclass(frozen=True)
class SearchLimits:
    """When a search ends. cap_ms always holds, a depth has no fixed duration."""

    preset: str = "BALANCED"
    depth: int | None = None
    time_ms: int | None = 1000
    nodes: int | None = None
    multipv: int = 3
    cap_ms: int = 60_000

    def __post_init__(self):
        _whole("depth", self.depth, 1, 60, True)
        _whole("time_ms", self.time_ms, 10, 3_600_000, True)
        _whole("nodes", self.nodes, 1, 10**12, True)
        _whole("multipv", self.multipv, 1, MAX_LINES)
        _whole("cap_ms", self.cap_ms, 100, 3_600_000)
        if self.depth is None and self.time_ms is None and self.nodes is None:
            raise ValueError("A search needs a depth, a time or a node limit")

    @property
    def seconds(self) -> float:
        return min(self.time_ms or self.cap_ms, self.cap_ms) / 1000

    def describe(self) -> str:
        parts = []
        if self.depth:
            parts.append(f"depth {self.depth}")
        if self.time_ms:
            parts.append(f"{self.time_ms / 1000:g} s")
        if self.nodes:
            parts.append(f"{self.nodes:,} nodes")
        return ", ".join(parts)


@dataclass(frozen=True)
class EngineSettings:
    enabled: bool = True
    path: str | None = None  # None searches the local installation.
    threads: int = 4
    hash_mb: int = 256
    multipv: int = 3
    preset: str = "BALANCED"
    show_wdl: bool = True
    custom: dict = field(
        default_factory=lambda: dict(depth=18, time_ms=10_000, nodes=None)
    )
    cap_ms: int = 60_000  # Hard end of depth and node searches.
    cache_size: int = 256
    startup_s: int = 15
    stop_s: int = 3  # A search that ignores "stop" for longer is killed.
    max_restarts: int = 3  # Automatic restarts within one minute.

    def __post_init__(self):
        for name in ("enabled", "show_wdl"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"engine.{name} must be true or false")
        if self.path is not None and (
            not isinstance(self.path, str) or not self.path.strip()
        ):
            raise ValueError("engine.path must be null or a file name")
        for name, low, high in (
            ("threads", 1, 1024),
            ("hash_mb", 1, 65_536),
            ("cache_size", 0, 100_000),
            ("startup_s", 1, 120),
            ("stop_s", 1, 60),
            ("max_restarts", 0, 20),
        ):
            _whole(name, getattr(self, name), low, high)
        if self.preset not in PRESETS:
            raise ValueError(f"engine.preset must be one of {', '.join(PRESETS)}")
        if not isinstance(self.custom, dict) or set(self.custom) - {
            "depth", "time_ms", "nodes",
        }:  # fmt: skip
            raise ValueError("engine.custom accepts depth, time_ms and nodes")
        self.limits(CUSTOM)

    def limits(self, preset: str | None = None) -> SearchLimits:
        name = preset or self.preset
        values = self.custom if name == CUSTOM else FIXED[name]
        full = dict(depth=None, time_ms=None, nodes=None) | values
        return SearchLimits(name, multipv=self.multipv, cap_ms=self.cap_ms, **full)

    def fitting(self, options: dict[str, tuple[int, int]]) -> "EngineSettings":
        """Keep within what this engine and this computer can do.

        options maps option names of the engine to their smallest and largest
        value. One logical processor always stays free for the window.
        """

        def clip(value, name, upper):
            low, high = options.get(name, (1, value))
            return max(low, min(value, high, upper))

        return replace(
            self,
            threads=clip(self.threads, "Threads", max(1, (os.cpu_count() or 2) - 1)),
            hash_mb=clip(self.hash_mb, "Hash", 65_536),
            multipv=clip(self.multipv, "MultiPV", MAX_LINES),
        )


def load_settings(path: Path = Path("config.yaml")) -> EngineSettings:
    if not path.is_file():
        return EngineSettings()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Cannot load {path}: {exc}") from exc
    raw = raw.get("engine", {})
    if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(EngineSettings)}:
        raise ValueError("Unknown or malformed engine settings")
    return EngineSettings(**raw)
