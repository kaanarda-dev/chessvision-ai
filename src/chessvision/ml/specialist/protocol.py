"""The experiment plan, frozen before the first weight changes. No PyTorch."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import yaml

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.specialist.export import verify as verify_export
from chessvision.specialist.matching import METHODS
from chessvision.specialist.settings import Settings

from ..core.configuration import (
    DataConfig,
    DeviceConfig,
    ExperimentConfig,
    MLConfig,
    ModelConfig,
    TrainingConfig,
)
from ..training.experiment import software

STRATEGIES = ("scratch", "fine_tune")
LEDGER = "final_access.json"


@dataclass(frozen=True)
class Plan:
    epochs: int = 40
    batch_size: int = 32
    seeds: tuple[int, ...] = (42, 123, 2026)
    scratch_learning_rate: float = 1e-3
    fine_tune_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    final_rate_share: float = 0.01
    piece_draws: int = 140
    empty_draws: int = 240

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("experiment.seeds needs different integers")
        for name in ("piece_draws", "empty_draws"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"experiment.{name} must be a positive integer")
        if not 0 <= self.final_rate_share <= 1:
            raise ValueError("experiment.final_rate_share must be in 0..1")
        for strategy in STRATEGIES:
            for seed in self.seeds:
                self.config(strategy, seed)

    @property
    def draws(self) -> int:
        return (len(CLASSES) - 1) * self.piece_draws + self.empty_draws

    def config(self, strategy: str, seed: int, model=None, device="auto") -> MLConfig:
        rate = getattr(self, f"{strategy}_learning_rate")
        return MLConfig(
            model=model or ModelConfig(),
            device=DeviceConfig(target=device),
            # The specialist profile runs inside the "light" preset of Phase 5.
            data=DataConfig(self.batch_size, 0, "auto", "light", 0),
            experiment=ExperimentConfig(seed),
            training=TrainingConfig(
                epochs=self.epochs,
                learning_rate=rate,
                weight_decay=self.weight_decay,
                t_max=self.epochs,
                eta_min=rate * self.final_rate_share,
            ),
        )


def load_plan(path: Path | None = None) -> Plan:
    path = path or Path("specialist.yaml")
    if not path.is_file():
        return Plan()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf8"))
        return Plan(**raw.get("experiment", {}))
    except (yaml.YAMLError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid experiment settings: {exc}") from exc


def digest(value) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=True)
    return sha256(text.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def run_name(strategy: str, seed: int) -> str:
    return f"{strategy}_seed{seed}"


def class_table(rows: list[dict], plan: Plan) -> dict:
    """Training rows only. Shows what the sampler corrects."""
    result = {}
    total = sum(r["occurrences"] for r in rows)
    for c in CLASSES:
        own = [r for r in rows if r["class_id"] == c.id]
        seen = sum(r["occurrences"] for r in own)
        draws = plan.piece_draws if c.id else plan.empty_draws
        result[c.name] = dict(
            occurrences=seen,
            natural_share=seen / total,
            unique=len(own),
            tones=dict(Counter(r["tone"] for r in own)),
            highlighted=sum(r["highlighted"] for r in own),
            drawn=sum(r["rendered"] for r in own),
            draws_per_epoch=draws,
            sampled_share=draws / plan.draws,
        )
    return result


def create(
    root: Path,
    export: Path,
    plan: Plan,
    settings: Settings,
    general: dict,
    *,
    device="auto",
) -> Path:
    """Freeze everything that could later be tempting to change."""
    info = verify_export(export)
    if not info["training_ready"]:
        raise ValueError(f"The dataset is not ready: {info['open_points'][:3]}")
    if (root / LEDGER).is_file():
        opened = io.read(root / LEDGER)
        if info["signature"] in opened:
            raise ValueError(
                "The final boards of this dataset were already measured in "
                f"{opened[info['signature']]['run']}. A new experiment needs new ones"
            )
    parts = {
        k: io.rows(export / f"manifests/{k}.jsonl")
        for k in ("train", "validation", "test")
    }
    normal = {k: info["normalization"][k] for k in ("mean", "std")}
    protocol = dict(
        format=1,
        created=datetime.now().isoformat(timespec="seconds"),
        dataset=dict(version=info["version"], fingerprint=info["signature"]),
        export=str(export),
        device=device,
        training_samples=[r["sample_id"] for r in parts["train"]],
        validation_samples=[r["sample_id"] for r in parts["validation"]],
        # Identity only. No pixel of this part is used before the campaign.
        final_partition=dict(
            boards=sorted({r["board_id"] for r in parts["test"]}),
            squares=len(parts["test"]),
            fingerprint=digest(
                [[r["sample_id"], r["fingerprint"]] for r in parts["test"]]
            ),
        ),
        plan=asdict(plan) | dict(seeds=list(plan.seeds)),
        architecture=MLConfig().to_dict()["model"],
        optimizer=dict(
            name="AdamW",
            schedule="CosineAnnealingLR",
            t_max=plan.epochs,
            no_weight_decay="bias and BatchNorm parameters",
            precision="float32, TF32 off",
        ),
        strategies=dict(
            scratch=dict(
                initialization="Kaiming normal, one initialization per seed",
                normalization=normal,
                normalization_reason="statistics of the specialist training squares",
            ),
            fine_tune=dict(
                initialization="Phase 7 Model C, identical for every seed",
                normalization=general["normalization"],
                normalization_reason="the scale the pretrained weights were fitted to",
                frozen_layers="none",
                source=general,
            ),
        ),
        augmentation=asdict(settings.augmentation),
        sampling=dict(
            method="class-aware sampling, unweighted cross-entropy",
            draws_per_epoch=plan.draws,
            classes=class_table(parts["train"], plan),
        ),
        checkpoint_rule="macro F1, lower loss, accuracy, earlier epoch (validation)",
        selection_rule=dict(
            representative="best checkpoint rule across the seeds, then lower seed",
            primary="mean validation macro F1, lower mean loss, then fine_tune",
            template="macro F1 (validation), leave-one-out accuracy (training), order",
        ),
        template_methods=list(METHODS),
        final_methods=[
            "model_c",
            *(run_name(s, n) for s in STRATEGIES for n in plan.seeds),
            "template",
            "template_real",
        ],
        final_metrics=[
            "square, occupied and empty accuracy",
            "macro F1, piece type and piece color",
            "exact boards, mean and maximum errors",
            "king errors, false occupied, missed occupied",
            "cross-entropy, confidence, margin and ECE (networks only)",
        ],
        final_rule="One campaign after the selection is frozen. No change afterwards.",
        software=software(),
    )
    protocol["fingerprint"] = digest(protocol)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = root / f"phase842_{stamp}_{uuid4().hex[:6]}"
    run.mkdir()
    io.write(run / "protocol.json", protocol)
    return run


def load(run: Path) -> dict:
    """Refuse a plan that was edited after it was frozen."""
    if not (run / "protocol.json").is_file():
        raise ValueError(f"No specialist experiment in {run}")
    protocol = io.read(run / "protocol.json")
    body = {k: v for k, v in protocol.items() if k != "fingerprint"}
    if digest(body) != protocol["fingerprint"]:
        raise ValueError("The frozen protocol was changed")
    return protocol


def plan_of(protocol: dict) -> Plan:
    return Plan(**protocol["plan"])


def find(root: Path, name: str | None = None) -> Path:
    if name:
        path = root / name
        if Path(name).name != name or not (path / "protocol.json").is_file():
            raise ValueError(f"Unknown specialist experiment: {name}")
        return path
    found = sorted(p.parent for p in root.glob("phase842_*/protocol.json"))
    if not found:
        raise ValueError(f"No specialist experiment in {root}")
    return found[-1]
