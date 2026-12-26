"""Seeds and deterministic algorithms, scoped so experiments stay isolated."""

import os
from contextlib import contextmanager

import torch


@contextmanager
def experiment(seed: int, deterministic: bool = True):
    """Seed PyTorch for one block, then restore the caller's random state."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    before = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn
    flags = cudnn.deterministic, cudnn.benchmark
    # CUDA reads this once, when its first deterministic matrix product runs.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        try:
            torch.use_deterministic_algorithms(deterministic)
            cudnn.deterministic, cudnn.benchmark = deterministic, False
            yield
        finally:
            torch.use_deterministic_algorithms(before, warn_only=warn)
            cudnn.deterministic, cudnn.benchmark = flags


def random_state() -> dict:
    """Tensor-only state, compatible with restricted checkpoint loading."""
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_random_state(state: dict) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"] and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
