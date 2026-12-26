"""One training epoch and one deterministic evaluation pass."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..data.torch_dataset import ChessSquares
from .metrics import N

STATUS = ("unchanged", "augmented", "fallback", "protected")


class NonFiniteError(RuntimeError):
    """Raised before the optimizer can apply a damaged update."""


class TracedSquares(ChessSquares):
    """Add [index, status, rejected attempts, clipping rejections] per sample."""

    def __getitem__(self, key):
        epoch, i = key if isinstance(key, tuple) else (0, key)
        source = self.source
        result = source.transform(int(i), source.load(int(i)), int(epoch))
        image = source.norm.apply(result.image)
        trace = [
            int(i),
            STATUS.index(result.status),
            len(result.rejected),
            result.rejected.count("clipping"),
        ]
        return (
            torch.from_numpy(image),
            torch.tensor(int(result.class_id), dtype=torch.long),
            torch.tensor(trace, dtype=torch.long),
        )


def train_epoch(model, loader, optimizer, config, device, progress=None) -> dict:
    """Weight losses by sample count, including the final partial batch."""
    training = config.training
    model.train()
    loss_sum = correct = seen = 0
    norms, traces, labels = [], [], []
    parameters = [p for p in model.parameters() if p.requires_grad]
    start = perf_counter()
    for index, (x, y, trace) in enumerate(loader, 1):
        traces.append(trace.numpy().copy())
        labels.append(y.numpy().copy())
        x = x.to(device, non_blocking=True)
        target = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits, target, label_smoothing=training.label_smoothing
        )
        loss.backward()
        norm = nn.utils.get_total_norm([p.grad for p in parameters])
        # One transfer per batch protects the weights. Loss, accuracy and the
        # norm share it, so progress output needs no further synchronization.
        hits = (logits.detach().argmax(1) == target).sum()
        value, size, right = torch.stack(
            [loss.detach().double(), norm.double(), hits.double()]
        ).tolist()
        if not np.isfinite(value):
            raise NonFiniteError(f"Loss is {value} at batch {index}")
        if not np.isfinite(size):
            raise NonFiniteError(f"Gradient norm is {size} at batch {index}")
        if training.gradient_clipping is not None:
            nn.utils.clip_grads_with_norm_(parameters, training.gradient_clipping, norm)
        optimizer.step()
        seen += len(y)
        loss_sum += value * len(y)
        correct += int(right)
        norms.append(size)
        if progress:
            speed = seen / (perf_counter() - start)
            progress(index, len(loader), loss_sum / seen, correct / seen, speed)
    if not seen:
        raise ValueError("Training loader is empty")
    elapsed = perf_counter() - start
    return dict(
        loss=loss_sum / seen,
        accuracy=correct / seen,
        samples=seen,
        batches=len(norms),
        seconds=elapsed,
        gradient_norm_mean=float(np.mean(norms)),
        gradient_norm_max=float(np.max(norms)),
        gradient_norm_min=float(np.min(norms)),
        trace=np.concatenate(traces),
        labels=np.concatenate(labels),
    )


def evaluate(model, loader, device) -> dict:
    """Return sample-weighted loss, labels and logits. No weights change."""
    training = model.training
    model.eval()
    losses, labels, logits = [], [], []
    start = perf_counter()
    try:
        with torch.inference_mode():
            for x, y, *_ in loader:
                out = model(x.to(device, non_blocking=True))
                target = y.to(device, non_blocking=True)
                losses.append(
                    nn.functional.cross_entropy(out, target, reduction="none").cpu()
                )
                logits.append(out.cpu())
                labels.append(y)
    finally:
        model.train(training)
    values = torch.cat(losses).double()
    if not torch.isfinite(values).all():
        raise NonFiniteError("Validation loss is not finite")
    return dict(
        loss=float(values.mean()),
        labels=torch.cat(labels).numpy(),
        logits=torch.cat(logits),
        seconds=perf_counter() - start,
    )


def rejection_counts(trace: np.ndarray, labels: np.ndarray) -> dict:
    """Per-class totals for one epoch. A fallback has no accepted attempt."""
    result = {}
    for c in range(N):
        rows = trace[labels == c]
        status, rejected = rows[:, 1], rows[:, 2]
        fallback = int((status == STATUS.index("fallback")).sum())
        result[str(c)] = dict(
            views=len(rows),
            unchanged=int((status == STATUS.index("unchanged")).sum()),
            rejected_views=int((rejected > 0).sum()),
            rejected_attempts=int(rejected.sum()),
            clipping_attempts=int(rows[:, 3].sum()),
            fallback=fallback,
            attempts=len(rows) + int(rejected.sum()) - fallback,
        )
    return result
