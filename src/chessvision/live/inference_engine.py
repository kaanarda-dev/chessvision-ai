"""Classification backends behind one interface. No capture and no window."""

import logging
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from .models import Inference
from .placement import Placement

log = logging.getLogger("chessvision.live")
MODEL_NAME = "ChessVisionNetSpecialistV1"
WARMUP = 5


class Engine(Protocol):
    name: str
    backend: str
    device: str
    info: dict
    placement: object | None

    def classify(self, squares: np.ndarray) -> Inference: ...

    def close(self) -> None: ...


def check(squares: np.ndarray) -> np.ndarray:
    squares = np.asarray(squares)
    if squares.shape != (64, 64, 64, 3) or squares.dtype != np.uint8:
        raise ValueError("Expected 64 RGB uint8 squares of 64x64 pixels")
    return squares


def from_probabilities(p, preprocess_ms=0.0, inference_ms=0.0) -> Inference:
    """Top two classes, margin and entropy of a (64, 13) Softmax output."""
    p = np.asarray(p, np.float64)
    if p.shape != (64, 13) or not np.isfinite(p).all():
        raise ValueError("Expected finite output of shape (64, 13)")
    order = np.argsort(-p, axis=1, kind="stable")
    rows = np.arange(64)
    best, second = p[rows, order[:, 0]], p[rows, order[:, 1]]
    entropy = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(1)
    return Inference(
        order[:, 0],
        best,
        order[:, 1],
        best - second,
        entropy,
        "softmax",
        preprocess_ms,
        inference_ms,
        order[:, :3],
        np.take_along_axis(p, order[:, :3], 1),
    )


class SpecialistEngine:
    """The frozen Phase 8.4.2 network, loaded once and never changed."""

    backend = "specialist"

    def __init__(self, found, device, info: dict, placement=None):
        import torch

        self.placement = placement
        self.torch, self.found = torch, found
        self.target = torch.device(device)
        self.device = str(self.target)
        self.name = f"{MODEL_NAME} ({info['checkpoint']})"
        if found.model.training:
            raise ValueError("The model must be in evaluation mode")
        self.info = info
        self.mean = found.normalizer.mean
        self.std = found.normalizer.std
        for _ in range(WARMUP):
            self.classify(np.zeros((64, 64, 64, 3), np.uint8))

    def _sync(self) -> float:
        if self.target.type == "cuda":
            self.torch.cuda.synchronize()
        return perf_counter()

    def classify(self, squares: np.ndarray) -> Inference:
        """One batch of shape [64, 3, 64, 64], normalized exactly once."""
        from chessvision.ml.core.device import full_float32

        torch = self.torch
        start = perf_counter()
        x = np.stack([self.found.normalizer.apply(s) for s in check(squares)])
        ready = self._sync()
        with full_float32(), torch.inference_mode():
            logits = self.found.model(torch.from_numpy(x).to(self.target))
            p = logits.double().softmax(1).cpu().numpy()
        end = self._sync()
        return from_probabilities(p, 1000 * (ready - start), 1000 * (end - ready))

    def gpu_memory_mib(self) -> float | None:
        if self.target.type != "cuda":
            return None
        return self.torch.cuda.memory_reserved(self.target) / 2**20

    def close(self) -> None:
        self.found = None
        if self.target.type == "cuda":
            self.torch.cuda.empty_cache()


class TemplateEngine:
    """Nearest reviewed training square. Its score is not a probability."""

    backend, device = "template", "cpu"

    def __init__(self, matcher, info: dict | None = None, placement=None):
        self.placement = placement
        self.matcher = matcher
        self.info = info or {}
        self.name = f"Template matching ({matcher.method})"

    def classify(self, squares: np.ndarray) -> Inference:
        start = perf_counter()
        costs = self.matcher.costs(check(squares))
        table = np.full((64, 13), np.inf)
        for c in np.unique(self.matcher.labels):
            table[:, c] = costs[:, self.matcher.labels == c].min(1)
        order = np.argsort(table, axis=1, kind="stable")
        rows = np.arange(64)
        best, second = table[rows, order[:, 0]], table[rows, order[:, 1]]
        margin = second - best
        return Inference(
            order[:, 0],
            margin / np.maximum(second, 1e-9),
            order[:, 1],
            margin,
            None,
            "separation",
            0.0,
            1000 * (perf_counter() - start),
            order[:, :3],
            np.take_along_axis(table, order[:, :3], 1),
        )

    def gpu_memory_mib(self) -> None:
        return None

    def close(self) -> None:
        pass


def _device_name(device) -> str:
    if device.type != "cuda":
        return "CPU"
    import torch

    return torch.cuda.get_device_name(device).removeprefix("NVIDIA ")


def load_engine(
    backend: str = "specialist",
    device: str = "auto",
    *,
    root: Path | None = None,
    run: str | None = None,
) -> Engine:
    """Find the frozen selection by its metadata and verify it before use.

    auto prefers CUDA and falls back to the CPU with a log message. An explicit
    cuda request without a working GPU is an error.
    """
    from chessvision.ml.specialist import campaign, protocol, selection
    from chessvision.specialist.settings import default_specialist

    root = root or default_specialist() / "experiments"
    folder = protocol.find(root, run)
    plan, chosen = protocol.load(folder), selection.read(folder)
    info = dict(
        experiment=folder.name,
        protocol=plan["fingerprint"],
        selection=chosen["fingerprint"],
        dataset=plan["dataset"]["version"],
    )
    data = campaign.SpecialistData(Path(plan["export"]), "train")
    placement = Placement(*selection.arrays(data))
    if backend == "template":
        matcher = campaign.matchers(plan, chosen)["template"]
        info["templates"] = len(matcher.labels)
        return TemplateEngine(matcher, info, placement)
    if backend != "specialist":
        raise ValueError(f"Unknown backend {backend!r}")
    from chessvision.ml.core.device import select_device

    picked = select_device(device)
    name = chosen["primary"]
    found = campaign.networks(folder, plan, chosen, [name], picked.device)[name]
    info |= dict(
        checkpoint=name,
        architecture=plan["architecture"]["name"],
        epoch=found.record["epoch"],
        model_fingerprint=found.fingerprint,
        normalization=dict(
            mean=np.asarray(found.normalizer.mean).ravel().tolist(),
            std=np.asarray(found.normalizer.std).ravel().tolist(),
        ),
        input=[64, 3, 64, 64],
        output=[64, 13],
        device_reason=picked.reason,
        gpu=_device_name(picked.device),
    )
    log.info("Loaded %s from %s on %s", name, folder.name, picked.device)
    return SpecialistEngine(found, picked.device, info, placement)
