"""Windows-safe DataLoader creation with epoch-aware deterministic order."""

import cv2
import torch
from torch.utils.data import DataLoader, Sampler

from .torch_dataset import ChessSquares


class EpochSampler(Sampler):
    """Reuse the Phase 5 order and attach the epoch to every index."""

    def __init__(self, data: ChessSquares, limit: int | None = None):
        self.data = data
        self.limit = limit
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        self.epoch = epoch

    def __iter__(self):
        epoch = self.epoch
        for i in self.data.source.order(epoch)[: self.limit]:
            yield epoch, int(i)

    def __len__(self):
        n = len(self.data)
        return n if self.limit is None else min(n, self.limit)


def start_worker(_):
    """One OpenCV and one PyTorch thread per process avoids oversubscription."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make_loader(
    data: ChessSquares,
    batch_size: int = 64,
    workers: int = 0,
    *,
    pin_memory: bool | str = "auto",
    device: torch.device | str = "cpu",
    persistent: bool = True,
    prefetch: int = 2,
    limit: int | None = None,
    drop_last: bool = False,
) -> DataLoader:
    """Call loader.sampler.set_epoch(n) before iterating over epoch n."""
    if pin_memory == "auto":
        pin_memory = torch.device(device).type == "cuda"
    options = {}
    if workers:
        options = dict(
            persistent_workers=persistent,
            prefetch_factor=prefetch,
            worker_init_fn=start_worker,
            multiprocessing_context="spawn",
        )
    return DataLoader(
        data,
        batch_size=batch_size,
        sampler=EpochSampler(data, limit),
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        **options,
    )


def close_loader(loader: DataLoader) -> None:
    """Stop persistent workers now instead of at garbage collection."""
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()
    loader._iterator = None
