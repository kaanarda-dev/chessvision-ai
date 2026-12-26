"""Inference with verified, unchanged Phase 7 checkpoints on complete boards."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from chessvision.augmentation.loader import Normalizer
from chessvision.dataset import manifest as io

from .core.checkpoints import load_checkpoint
from .core.device import full_float32, select_device
from .core.reproducibility import experiment as reproducible
from .training.experiment import EXPERIMENTS, state_fingerprint


@dataclass
class Verified:
    key: str
    model: nn.Module
    normalizer: Normalizer
    fingerprint: str
    record: dict


def locate(value: str | Path | None, root: Path) -> tuple[Path, tuple[str, ...]]:
    """Accept a run name, a run folder or one best.pt inside a run."""
    from .training.experiment import find_run

    path = Path(value) if value else None
    if path and path.is_file():
        run = path.resolve().parent.parent
        keys = [
            k for k, e in EXPERIMENTS.items() if e.folder == path.resolve().parent.name
        ]
        if path.name != "best.pt" or not keys or not (run / "run.json").is_file():
            raise ValueError("Expected best.pt inside a Phase 7 run")
        return run, tuple(keys)
    if path and (path / "run.json").is_file():
        run = path.resolve()
    else:
        run = find_run(root, str(value) if value else None)
    return run, tuple(io.read(run / "run.json")["planned"])


def verify(run: Path, key: str, device) -> Verified:
    """Check architecture, classes, normalization, settings and exact weights."""
    info, spec = io.read(run / "run.json"), EXPERIMENTS[key]
    selected = io.read(run / spec.folder / "metrics.json")["best"]
    path = run / spec.folder / "best.pt"
    saved = load_checkpoint(
        path,
        device,
        kind="trained",
        dataset=info["dataset"],
        normalization=info["normalization"],
    )
    fingerprint = state_fingerprint(saved.model.state_dict())
    if fingerprint != selected["model_fingerprint"]:
        raise ValueError(f"Experiment {key}: weights are not the selected model")
    if saved.data["epoch"] != selected["epoch"]:
        raise ValueError(f"Experiment {key}: epoch differs from the selection")
    if saved.config.data.augmentation != spec.augmentation:
        raise ValueError(f"Experiment {key}: unexpected augmentation profile")
    if saved.config.device.tf32:
        raise ValueError("The selected model was not trained in full float32")
    normalization = saved.data["normalization"]
    return Verified(
        key,
        saved.model,
        Normalizer(normalization["mean"], normalization["std"]),
        fingerprint,
        dict(
            experiment=key,
            augmentation=spec.augmentation,
            epoch=saved.data["epoch"],
            architecture=saved.data["architecture"],
            architecture_version=saved.data["architecture_version"],
            model_fingerprint=fingerprint,
            normalization=normalization,
            training_dataset=info["dataset"],
            seed=saved.config.experiment.seed,
        ),
    )


def predict(found: Verified, boards: np.ndarray, device, batch_size=512) -> np.ndarray:
    """Return float32 logits (boards, squares, 13). Weights and buffers stay fixed."""
    if found.model.training:
        raise ValueError("The model must be in evaluation mode")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    squares = boards.reshape(-1, 64, 64, 3)
    out = []
    with (
        reproducible(found.record["seed"], True),
        full_float32(),
        torch.inference_mode(),
    ):
        for start in range(0, len(squares), batch_size):
            x = np.stack(
                [found.normalizer.apply(s) for s in squares[start : start + batch_size]]
            )
            out.append(found.model(torch.from_numpy(x).to(device)).float().cpu())
    logits = torch.cat(out)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite model output")
    if state_fingerprint(found.model.state_dict()) != found.fingerprint:
        raise RuntimeError("Model weights or buffers changed during evaluation")
    return logits.numpy().reshape(*boards.shape[:2], 13)


def probabilities(logits: np.ndarray, labels: np.ndarray) -> tuple:
    """Softmax and cross-entropy in float64."""
    log_p = torch.from_numpy(logits).double().log_softmax(-1).numpy()
    losses = -np.take_along_axis(log_p, np.asarray(labels)[..., None], -1)[..., 0]
    return np.exp(log_p), losses


__all__ = ["Verified", "locate", "predict", "probabilities", "select_device", "verify"]
