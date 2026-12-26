"""Phase 5 samples as tensors. Augmentation and scaling stay in one place."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from chessvision.augmentation.loader import Dataset as SquareSource
from chessvision.augmentation.presets import preset

PIXELS = 64 * 64 * 3
MASK = 64 * 64


class CachedSource(SquareSource):
    """Keep verified pixels and silhouettes in RAM shared by all workers.

    Entries hold original data, never augmented views. Each is verified by the
    parent class before it is stored. Workers may fill the same entry twice, but
    both write identical bytes and set the flag last.
    """

    def __init__(self, root: Path, split: str = "train", *, cache_mib=0, **options):
        super().__init__(root, split, **options)
        self.cached = min(len(self), cache_mib * 2**20 // (PIXELS + MASK))
        if self.cached:
            n = self.cached
            self.images = torch.zeros((n, 64, 64, 3), dtype=torch.uint8)
            self.masks = torch.zeros((n, 64, 64), dtype=torch.uint8)
            self.ready = torch.zeros((n, 2), dtype=torch.uint8)
            for tensor in (self.images, self.masks, self.ready):
                tensor.share_memory_()

    def _get(self, i, store, column, compute):
        if i >= self.cached:
            return compute(i)
        if not self.ready[i, column]:
            value = compute(i)
            store[i].numpy()[:] = value
            self.ready[i, column] = 1
            return value
        return store[i].numpy().copy()

    def load(self, i):
        if not self.cached:
            return super().load(i)
        return self._get(i, self.images, 0, super().load)

    def mask(self, i):
        if not self.cached:
            return super().mask(i)
        return self._get(i, self.masks, 1, super().mask)


class ChessSquares(TorchDataset):
    """Return ([3,64,64] float32, int64 scalar) for index or (epoch, index)."""

    def __init__(self, source: SquareSource):
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        # The sampler sends the epoch with every index. Persistent workers thus
        # never depend on a stale copy of an epoch attribute.
        epoch, i = key if isinstance(key, tuple) else (0, key)
        image, label = self.source.item(int(i), int(epoch))
        return torch.from_numpy(image), torch.tensor(int(label), dtype=torch.long)


def open_split(
    root: Path,
    split: str = "train",
    *,
    augmentation: str = "standard",
    augmentation_config: Path | None = None,
    seed: int = 42,
    cache_mib: int = 0,
    output: Path | None = None,
    final_evaluation: bool = False,
) -> ChessSquares:
    """Verify the dataset receipt once and open one split.

    The test split stays closed unless final_evaluation is stated explicitly.
    """
    if split == "test" and not final_evaluation:
        raise ValueError("The test split is reserved for the final evaluation")
    name = augmentation if split == "train" else "none"
    return ChessSquares(
        CachedSource(
            root,
            split,
            cache_mib=cache_mib,
            output=output,
            seed=seed,
            config=preset(name, augmentation_config),
        )
    )


def balanced_indices(source: SquareSource, per_class: int, seed: int = 42):
    """Pick the same number of source squares from every class."""
    if type(per_class) is not int or per_class < 1:
        raise ValueError("Positive per-class count required")
    labels = np.array([r["class_id"] for r in source.rows])
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(13):
        ids = np.flatnonzero(labels == c)
        if len(ids) < per_class:
            raise ValueError(f"Class {c} has only {len(ids)} samples")
        chosen.extend(rng.choice(ids, per_class, replace=False).tolist())
    return chosen


def stack(source: SquareSource, indices, epoch: int = 0):
    """Build one in-memory batch without a DataLoader."""
    items = [source.item(int(i), epoch) for i in indices]
    images = np.stack([x for x, _ in items])
    labels = np.array([y for _, y in items], np.int64)
    return torch.from_numpy(images), torch.from_numpy(labels)
