"""Atomic, restricted-load checkpoints with an explicit data contract."""

import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import torch

from chessvision import __version__
from chessvision.dataset.classes import registry

from ..models.registry import build_model
from .configuration import MLConfig
from .reproducibility import random_state

FORMAT = 2  # Version 2 adds the training record. Version 1 stays readable.
KINDS = ("diagnostic", "trained")
REQUIRED = {
    "format",
    "kind",
    "application",
    "torch",
    "architecture",
    "architecture_version",
    "model",
    "classes",
    "dataset",
    "normalization",
    "input",
    "seed",
    "config",
    "optimizer",
    "scheduler",
    "epoch",
    "metrics",
    "random_state",
    "training",
}


@dataclass(frozen=True)
class Checkpoint:
    model: torch.nn.Module
    config: MLConfig
    data: dict


def dataset_info(data) -> tuple[dict, dict]:
    """Describe a verified Phase 5 Dataset for save_checkpoint."""
    return (
        dict(version=data.version, fingerprint=data.signature),
        dict(mean=data.norm.mean.tolist(), std=data.norm.std.tolist()),
    )


def save_checkpoint(
    path: Path,
    model,
    config: MLConfig,
    *,
    kind: str,
    dataset: dict,
    normalization: dict,
    optimizer=None,
    scheduler=None,
    epoch: int | None = None,
    metrics: dict | None = None,
    include_random_state: bool = False,
    training: dict | None = None,
) -> Path:
    if kind not in KINDS:
        raise ValueError(f"Checkpoint kind must be one of {KINDS}")
    if kind == "trained" and (epoch is None or not metrics):
        raise ValueError("A trained checkpoint requires its epoch and metrics")
    if model.config != config.model:
        raise ValueError("Model and experiment configuration differ")
    payload = dict(
        format=FORMAT,
        kind=kind,
        application=__version__,
        torch=str(torch.__version__),
        architecture=config.model.name,
        architecture_version=model.VERSION,
        model=model.state_dict(),
        classes=registry(),
        dataset=dict(dataset),
        normalization=dict(normalization),
        input=dict(shape=[3, 64, 64], dtype="float32", color="RGB", layout="CHW"),
        seed=config.experiment.seed,
        config=config.to_dict(),
        optimizer=optimizer.state_dict() if optimizer else None,
        scheduler=scheduler.state_dict() if scheduler else None,
        epoch=epoch,
        metrics=metrics,
        random_state=random_state() if include_random_state else None,
        training=training,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def load_checkpoint(
    path: Path,
    device="cpu",
    *,
    kind: str | None = None,
    dataset: dict | None = None,
    normalization: dict | None = None,
) -> Checkpoint:
    """Never unpickles arbitrary objects. Returns the model in evaluation mode."""
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as exc:
        raise ValueError(f"Unreadable or unsafe checkpoint: {path}") from exc
    if isinstance(data, dict) and data.get("format") == 1:
        data = {**data, "format": FORMAT, "training": None}
    if not isinstance(data, dict) or set(data) != REQUIRED or data["format"] != FORMAT:
        raise ValueError("Unsupported checkpoint format")
    if data["kind"] not in KINDS or (kind and data["kind"] != kind):
        raise ValueError(f"Checkpoint kind is {data['kind']!r}, expected {kind!r}")
    if data["classes"] != registry():
        raise ValueError("Checkpoint class mapping does not match this application")
    config = MLConfig.from_mapping(data["config"])
    if data["architecture"] != config.model.name:
        raise ValueError("Checkpoint architecture name is inconsistent")
    if dataset is not None and data["dataset"] != dataset:
        raise ValueError("Checkpoint belongs to a different dataset version")
    if normalization is not None and data["normalization"] != normalization:
        raise ValueError("Checkpoint uses different normalization statistics")
    model = build_model(config.model, seed=data["seed"])
    if data["architecture_version"] != model.VERSION:
        raise ValueError("Checkpoint architecture version is incompatible")
    try:
        model.load_state_dict(data["model"])
    except RuntimeError as exc:
        raise ValueError("Checkpoint weights do not fit the architecture") from exc
    return Checkpoint(model.to(device).eval(), config, data)
