"""Forward-pass contract checks with random weights."""

import torch

from ..core.device import full_float32
from ..models.chessvision_net import predict_probabilities
from ..models.registry import build_model

# Errors are relative to the largest logit, so small random logits hide nothing.
# Full float32 differs only by summation order. TF32 keeps about 3 decimal digits.
STRICT = 1e-4
DEFAULT = 5e-3
SIZES = (1, 8, 16, 32, 64, 128)


def forward_test(config, device, images=None, sizes=SIZES) -> dict:
    """Check shapes, types and finiteness, then compare the device with CPU."""
    seed = config.experiment.seed
    reference = build_model(config.model, seed).eval()
    model = build_model(config.model, seed).to(device).eval()
    rng = torch.Generator().manual_seed(seed)
    rows = []
    sources = [("synthetic", torch.randn(max(sizes), 3, 64, 64, generator=rng))]
    if images is not None:
        sources.append(("training", images))
    for source, pool in sources:
        for size in sizes:
            if size > len(pool):
                rows.append(dict(source=source, batch=size, status="too few images"))
                continue
            x = pool[:size]
            try:
                with torch.inference_mode():
                    moved = x.to(device)
                    logits = model(moved)
                    again = model(moved)
                    expected = reference(x)
                    with full_float32():
                        strict = model(moved)
                sums = predict_probabilities(model, moved).sum(1)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append(dict(source=source, batch=size, status="out of memory"))
                continue
            scale = float(expected.abs().max())
            error = float((logits.cpu() - expected).abs().max()) / scale
            exact = float((strict.cpu() - expected).abs().max()) / scale
            passed = (
                logits.shape == (size, config.model.classes)
                and logits.device.type == torch.device(device).type
                and logits.dtype == torch.float32
                and bool(torch.isfinite(logits).all())
                and torch.equal(logits, again)
                and bool((sums - 1).abs().max() < 1e-5)
                and exact < STRICT
                and error < DEFAULT
            )
            rows.append(
                dict(
                    source=source,
                    batch=size,
                    status="pass" if passed else "FAIL",
                    output=list(logits.shape),
                    dtype=str(logits.dtype),
                    device=str(logits.device),
                    repeatable=torch.equal(logits, again),
                    max_probability_sum_error=float((sums - 1).abs().max()),
                    relative_cpu_difference=error,
                    relative_cpu_difference_full_float32=exact,
                )
            )
    return dict(
        weights="random initialization, predictions have no meaning",
        tolerance=dict(full_float32=STRICT, default_settings=DEFAULT),
        passed=all(r["status"] in ("pass", "too few images") for r in rows),
        rows=rows,
    )
