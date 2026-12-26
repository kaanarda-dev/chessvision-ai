"""Strict ML settings. This module works without PyTorch."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from chessvision.augmentation.models import NAMES
from chessvision.dataset.classes import CLASSES

DEFAULT = Path("ml.yaml")


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false")


@dataclass(frozen=True)
class ModelConfig:
    name: str = "ChessVisionNetV1"
    input_channels: int = 3
    input_size: int = 64
    classes: int = 13
    channels: tuple[int, ...] = (32, 64, 128, 256)
    dropout: float = 0.25

    def __post_init__(self):
        if not isinstance(self.channels, (list, tuple)) or len(self.channels) != 4:
            raise ValueError("model.channels requires four integers")
        object.__setattr__(self, "channels", tuple(self.channels))
        for value in self.channels:
            _integer(value, "model.channels", 1, 2048)
        # The dataset contract is fixed, so other values can only be mistakes.
        for name, expected in (
            ("input_channels", 3),
            ("input_size", 64),
            ("classes", len(CLASSES)),
        ):
            value = getattr(self, name)
            if type(value) is not int or value != expected:
                raise ValueError(f"model.{name} must be {expected}")
        if type(self.dropout) not in (int, float) or not 0 <= self.dropout < 1:
            raise ValueError("model.dropout must be in [0, 1)")


@dataclass(frozen=True)
class DeviceConfig:
    target: str = "auto"
    mixed_precision: bool = False
    tf32: bool = False

    def __post_init__(self):
        if self.target not in ("auto", "cuda", "cpu"):
            raise ValueError("device.target must be auto, cuda or cpu")
        _boolean(self.mixed_precision, "device.mixed_precision")
        _boolean(self.tf32, "device.tf32")


@dataclass(frozen=True)
class DataConfig:
    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool | str = "auto"
    augmentation: str = "standard"
    cache_mib: int = 128

    def __post_init__(self):
        _integer(self.batch_size, "data.batch_size", 1, 4096)
        _integer(self.num_workers, "data.num_workers", 0, 32)
        _integer(self.cache_mib, "data.cache_mib", 0, 16384)
        if self.pin_memory != "auto":
            _boolean(self.pin_memory, "data.pin_memory")
        if self.augmentation not in NAMES:
            raise ValueError(f"data.augmentation must be one of {', '.join(NAMES)}")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    deterministic: bool = True

    def __post_init__(self):
        _integer(self.seed, "experiment.seed", 0, 2**63 - 1)
        _boolean(self.deterministic, "experiment.deterministic")


def _number(value, name, low, high, *, open_low=False):
    if (
        type(value) not in (int, float)
        or not low <= value <= high
        or (open_low and value == low)
    ):
        raise ValueError(f"{name} must be a number in {low}..{high}")


@dataclass(frozen=True)
class TrainingConfig:
    """AdamW with cosine annealing. Only weights of rank two or more decay."""

    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    t_max: int = 30
    eta_min: float = 1e-5
    label_smoothing: float = 0.0
    gradient_clipping: float | None = None

    def __post_init__(self):
        _integer(self.epochs, "training.epochs", 1, 1000)
        _integer(self.t_max, "training.t_max", 1, 1000)
        _number(self.learning_rate, "training.learning_rate", 0, 1, open_low=True)
        _number(self.weight_decay, "training.weight_decay", 0, 1)
        _number(self.eta_min, "training.eta_min", 0, self.learning_rate)
        _number(self.label_smoothing, "training.label_smoothing", 0, 0.5)
        if self.gradient_clipping is not None:
            _number(
                self.gradient_clipping,
                "training.gradient_clipping",
                0,
                1e6,
                open_low=True,
            )


SECTIONS = dict(
    model=ModelConfig,
    device=DeviceConfig,
    data=DataConfig,
    experiment=ExperimentConfig,
    training=TrainingConfig,
)


@dataclass(frozen=True)
class MLConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    data: DataConfig = field(default_factory=DataConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_mapping(cls, raw):
        if not isinstance(raw, dict) or set(raw) - set(SECTIONS):
            raise ValueError(f"Expected ML sections: {', '.join(SECTIONS)}")
        parts = {}
        for name, kind in SECTIONS.items():
            values = raw.get(name, {})
            if not isinstance(values, dict) or set(values) - set(
                kind.__dataclass_fields__
            ):
                raise ValueError(f"Invalid settings in ML section {name}")
            parts[name] = kind(**values)
        return cls(**parts)

    def to_dict(self):
        result = asdict(self)
        result["model"]["channels"] = list(self.model.channels)
        return result


def load_ml_config(path: Path | None = None) -> MLConfig:
    """Use ./ml.yaml when present. An explicit path must exist."""
    if path is None:
        if not DEFAULT.is_file():
            return MLConfig()
        path = DEFAULT
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot load {path}: {exc}") from exc
    return MLConfig.from_mapping(raw)
