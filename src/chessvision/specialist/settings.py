"""Checked settings of the specialist dataset. Defaults equal specialist.yaml."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from chessvision.augmentation.models import Config
from chessvision.dataset import manifest as io

CATEGORIES = (
    "start",
    "opening",
    "middlegame",
    "endgame",
    "black_bottom",
    "highlighted",
)
PURPOSES = ("training", "final")
PROBABILITIES = dict(
    brightness=0.25,
    contrast=0.15,
    move=0.35,
    scale=0.25,
    crop=0.05,
    jpeg=0.15,
    resolution=0.2,
    blur=0.05,
)


def default_specialist() -> Path:
    """Beside the other local data, never inside the repository or OneDrive."""
    return io.default_root().parent / "specialist"


@dataclass(frozen=True)
class Augmentation:
    limit: int = 2
    shift: int = 2
    zoom: float = 0.04
    background_swap: float = 0.15
    highlight_swap: float = 0.15
    probabilities: dict = field(default_factory=lambda: dict(PROBABILITIES))

    def __post_init__(self):
        for value in (self.background_swap, self.highlight_swap):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Swap probabilities must be between 0 and 1")
        if self.background_swap + self.highlight_swap > 1:
            raise ValueError("Swap probabilities add up to more than 1")
        if set(self.probabilities) - set(PROBABILITIES):
            raise ValueError("Unsupported specialist augmentation")
        self.config()

    def config(self) -> Config:
        """The existing Phase 5 pipeline with milder, theme-preserving steps."""
        return Config(
            name="light",
            limit=self.limit,
            shift=self.shift,
            zoom=self.zoom,
            hue=0.0,
            probabilities=dict(self.probabilities),
        )


@dataclass(frozen=True)
class Settings:
    theme_id: str = "green_cream_01"
    style_id: str = "classic_shaded_01"
    targets: dict = field(
        default_factory=lambda: dict(zip(CATEGORIES, (1, 5, 10, 5, 5, 5), strict=True))
    )
    final_target: int = 10
    minimum_positions: int = 1
    minimum_resolutions: int = 2
    minimum_sessions: int = 2
    validation_share: float = 0.2
    split_seed: int = 42
    augmentation: Augmentation = field(default_factory=Augmentation)

    def __post_init__(self):
        if set(self.targets) != set(CATEGORIES):
            raise ValueError(f"Targets need exactly: {', '.join(CATEGORIES)}")
        numbers = [
            *self.targets.values(),
            self.final_target,
            self.minimum_positions,
            self.minimum_resolutions,
            self.minimum_sessions,
            self.split_seed,
        ]
        if any(type(v) is not int or v < 0 for v in numbers):
            raise ValueError("Targets and minimums must be integers from 0")
        if not 0 < self.validation_share < 0.5:
            raise ValueError("validation_share must be between 0 and 0.5")
        if not all(
            v and v.replace("_", "").isalnum() for v in (self.theme_id, self.style_id)
        ):
            raise ValueError("Theme and style IDs use letters, digits and _")


def load_settings(path: Path | None = None) -> Settings:
    path = path or Path("specialist.yaml")
    if not path.is_file():
        return Settings()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf8"))["specialist"]
        augmentation = Augmentation(**raw.pop("augmentation", {}))
        return Settings(**raw, augmentation=augmentation)
    except (yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid specialist settings: {exc}") from exc
