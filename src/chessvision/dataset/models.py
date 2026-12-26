"""Portable rendering recipe and generation policy."""

from dataclasses import asdict, dataclass, field

from .classes import CLASSES, category

SPLITS = ("train", "validation", "test")
PROFILES = {"smoke": 20, "pilot": 500, "full": 5000}
RESOLUTIONS = (512, 640, 800, 1024, 1280)


@dataclass(frozen=True)
class Plan:
    profile: str = "smoke"
    seed: int = 42
    protocol: str = "grouped"
    strategy: str = "mixed"
    resolutions: tuple[int, ...] = RESOLUTIONS
    quotas: dict[str, int] = field(default_factory=dict)
    attempts: int | None = None

    def __post_init__(self) -> None:
        if self.profile not in PROFILES or self.protocol not in ("grouped", "style"):
            raise ValueError("Unknown profile or split protocol")
        if self.strategy not in ("mixed", "opening", "capture"):
            raise ValueError("Unknown position strategy")
        if not self.resolutions or any(
            type(r) is not int or r % 8 or not 256 <= r <= 2048
            for r in self.resolutions
        ):
            raise ValueError("Resolution must be a multiple of eight in 256..2048")
        for key, amount in self.quotas.items():
            if (
                category(key).name != key
                or type(amount) is not int
                or not 1 <= amount <= 50000
            ):
                raise ValueError("Use class name and a positive quota up to 50000")
        if self.attempts is not None and self.attempts < 1:
            raise ValueError("Positive attempt limit required")

    @property
    def targets(self) -> dict[str, int]:
        return {
            c.name: self.quotas.get(c.name, PROFILES[self.profile]) for c in CLASSES
        }

    @property
    def limit(self) -> int:
        return self.attempts or 3 * max(self.targets.values()) + 40

    def serialize(self) -> dict:
        return dict(asdict(self), resolutions=list(self.resolutions))


@dataclass(frozen=True)
class Recipe:
    theme: str
    style: str
    resolution: int
    orientation: str
    border: int = 0
    labels: bool = False
    scale: float = 0.91
    dx: float = 0
    dy: float = 0
    material_seed: int = 0
