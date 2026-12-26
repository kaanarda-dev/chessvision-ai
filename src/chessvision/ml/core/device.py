"""Device selection backed by an actual CUDA computation."""

import logging
import platform
from contextlib import contextmanager
from dataclasses import dataclass

import torch

log = logging.getLogger("chessvision.ml")
TOLERANCE = 1e-4


@dataclass(frozen=True)
class Selection:
    device: torch.device
    requested: str
    reason: str


@contextmanager
def full_float32():
    """Disable TF32, which shortens float32 mantissas in CUDA convolutions."""
    before = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


def verify_cuda(size: int = 512, seed: int = 0) -> dict:
    """Multiply float32 matrices on both devices and compare the results."""
    if not torch.cuda.is_available():
        built = torch.version.cuda
        return dict(
            ok=False,
            reason="CPU-only PyTorch build"
            if built is None
            else f"No usable CUDA device for the CUDA {built} build",
        )
    try:
        rng = torch.Generator().manual_seed(seed)
        a, b = (torch.randn(size, size, generator=rng) for _ in range(2))
        expected = a @ b
        actual = (a.cuda() @ b.cuda()).cpu()
    except RuntimeError as exc:
        return dict(ok=False, reason=f"CUDA computation failed: {exc}")
    error = float((actual - expected).abs().max() / expected.abs().max())
    ok = error < TOLERANCE
    return dict(
        ok=ok,
        reason="CUDA computation matches CPU" if ok else "CUDA result differs from CPU",
        max_relative_error=error,
        tolerance=TOLERANCE,
        matrix=size,
    )


def select_device(target: str = "auto") -> Selection:
    """auto falls back to CPU with a warning. An explicit cuda request fails."""
    if target not in ("auto", "cuda", "cpu"):
        raise ValueError("Device must be auto, cuda or cpu")
    if target == "cpu":
        return Selection(torch.device("cpu"), target, "CPU requested")
    check = verify_cuda()
    if check["ok"]:
        return Selection(torch.device("cuda", 0), target, check["reason"])
    if target == "cuda":
        raise ValueError(f"CUDA requested but unavailable. {check['reason']}")
    log.warning("Falling back to CPU. %s", check["reason"])
    return Selection(torch.device("cpu"), target, f"CPU fallback. {check['reason']}")


def environment() -> dict:
    """Installed versions and GPU properties, without personal identifiers."""
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        device_count=torch.cuda.device_count(),
        cudnn=torch.backends.cudnn.version(),
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cpu_threads=torch.get_num_threads(),
    )
    if info["cuda_available"]:
        gpu = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            device_name=torch.cuda.get_device_name(0),
            compute_capability=f"{gpu.major}.{gpu.minor}",
            vram_total_mib=total / 2**20,
            vram_free_mib=free / 2**20,
        )
    return info
