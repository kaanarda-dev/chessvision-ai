"""Isolated optimization checks. Every function trains a temporary model."""

import copy
from time import perf_counter

import torch
from torch import nn

from chessvision.augmentation.loader import Dataset as SquareSource

from ..core.reproducibility import experiment
from ..data.torch_dataset import balanced_indices, stack
from ..models.registry import build_model


def gradient_norm(model) -> float:
    squares = [p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None]
    return float(torch.stack(squares).sum().sqrt())


def _training_only(source: SquareSource):
    if source.split != "train":
        raise ValueError("Diagnostics may only use the training split")
    if source.config.name != "none":
        raise ValueError("Disable augmentation for the sanity subset")


def gradient_check(config, device, images, labels, lr=1e-3) -> dict:
    """One forward, backward and AdamW step with per-parameter inspection."""
    baseline = build_model(config.model, config.experiment.seed)
    frozen = {k: v.clone() for k, v in baseline.state_dict().items()}
    with experiment(config.experiment.seed, config.experiment.deterministic):
        model = copy.deepcopy(baseline).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        x, y = images.to(device), labels.to(device)
        loss = nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        rows = []
        for name, p in model.named_parameters():
            g = p.grad
            rows.append(
                dict(
                    name=name,
                    shape=list(p.shape),
                    has_gradient=g is not None,
                    finite=g is not None and bool(torch.isfinite(g).all()),
                    norm=0.0 if g is None else float(g.norm()),
                    max_abs=0.0 if g is None else float(g.abs().max()),
                )
            )
        total = gradient_norm(model)
        optimizer.step()
        for row, (name, p) in zip(rows, model.named_parameters(), strict=True):
            row["max_update"] = float((p.detach() - before[name]).abs().max())
        with torch.no_grad():
            after = float(nn.functional.cross_entropy(model(x), y))
    unchanged = all(torch.equal(frozen[k], v) for k, v in baseline.state_dict().items())
    return dict(
        batch=len(labels),
        optimizer=dict(name="AdamW", lr=lr),
        loss=float(loss.detach()),
        uniform_loss=float(torch.log(torch.tensor(float(config.model.classes)))),
        loss_after_step=after,
        gradient_norm=total,
        baseline_unchanged=unchanged,
        passed=bool(
            torch.isfinite(loss)
            and unchanged
            and all(r["finite"] and r["norm"] > 0 and r["max_update"] > 0 for r in rows)
        ),
        parameters=rows,
    )


def overfit(
    config, device, source: SquareSource, *, per_class=3, steps=120, lr=1e-3
) -> tuple[dict, nn.Module]:
    """Memorize a tiny fixed training subset. This never measures generalization."""
    _training_only(source)
    if type(steps) is not int or not 1 <= steps <= 1000:
        raise ValueError("Steps must be in 1..1000")
    device = torch.device(device)
    gpu = device.type == "cuda"
    indices = balanced_indices(source, per_class, config.experiment.seed)
    x, y = (t.to(device) for t in stack(source, indices))
    history = []
    with experiment(config.experiment.seed, config.experiment.deterministic):
        model = build_model(config.model, config.experiment.seed).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for step in range(1, steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            norm = gradient_norm(model)
            optimizer.step()
            row = dict(
                step=step,
                loss=float(loss.detach()),
                accuracy=float((logits.argmax(1) == y).float().mean()),
                gradient_norm=norm,
                eval_loss=None,
                eval_accuracy=None,
            )
            if step % 5 == 0 or step in (1, steps):
                model.eval()
                with torch.inference_mode():
                    out = model(x)
                    row["eval_loss"] = float(nn.functional.cross_entropy(out, y))
                    row["eval_accuracy"] = float((out.argmax(1) == y).float().mean())
            history.append(row)
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated() if gpu else None
    evaluated = [r for r in history if r["eval_accuracy"] is not None]
    reached = [r["step"] for r in evaluated if r["eval_accuracy"] >= 0.95]
    last = evaluated[-1]
    report = dict(
        purpose="Memorization check on training squares, not generalization",
        dataset=source.version,
        split=source.split,
        augmentation=source.config.name,
        samples=len(indices),
        sample_ids=[source.rows[i]["sample_id"] for i in indices],
        device=str(device),
        optimizer=dict(name="AdamW", lr=lr, weight_decay=1e-4),
        seed=config.experiment.seed,
        steps=steps,
        elapsed_s=elapsed,
        peak_vram_mib=None if peak is None else peak / 2**20,
        final_eval_loss=last["eval_loss"],
        final_eval_accuracy=last["eval_accuracy"],
        first_eval_step_at_95=reached[0] if reached else None,
        passed=last["eval_accuracy"] >= 0.95,
        history=history,
    )
    return report, model.eval()
