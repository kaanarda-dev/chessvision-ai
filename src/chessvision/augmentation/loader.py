"""Lazy verified RGB samples and framework-independent float32 mini-batches."""

from pathlib import Path

import cv2
import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.dataset_builder import plan_at
from chessvision.dataset.deduplication import fingerprint
from chessvision.dataset.models import SPLITS
from chessvision.dataset.piece_assets import STYLES

from .audit import destination, verified
from .masks import coverage
from .models import Config
from .pipeline import augment
from .reproducibility import derive
from .validation import check_rgb


class Normalizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if (
            any(
                x.shape != (3,) or not np.isfinite(x).all()
                for x in (self.mean, self.std)
            )
            or (self.std <= 0).any()
        ):
            raise ValueError("Invalid training statistics")

    def apply(self, rgb, layout="CHW"):
        check_rgb(rgb)
        if layout not in ("HWC", "CHW"):
            raise ValueError("Expected HWC or CHW layout")
        x = rgb.astype(np.float32)
        x /= 255
        x -= self.mean
        x /= self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)) if layout == "CHW" else x

    def inverse(self, x):
        if x.shape == (3, 64, 64):
            x = x.transpose(1, 2, 0)
        if x.shape != (64, 64, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid standardized image")
        return np.rint((x * self.std + self.mean).clip(0, 1) * 255).astype(np.uint8)


class Dataset:
    """Only manifest records are resident. An index can be used in any worker."""

    def __init__(
        self,
        root: Path,
        split: str = "train",
        *,
        output: Path | None = None,
        seed: int = 42,
        config: Config | None = None,
    ):
        if split not in SPLITS:
            raise ValueError("Expected a known dataset split")
        self.root = root.resolve()
        self.output = destination(root, output)
        self.split = split
        self.seed = seed
        self.config = config or Config()
        receipt = verified(self.root, self.output)
        self.version = receipt["version"]
        self.signature = receipt["signature"]
        self.plan = plan_at(self.root)
        summary = io.read(root / "reports/summary.json")
        self.norm = Normalizer(
            summary["training_rgb_mean"], summary["training_rgb_std"]
        )
        self.rows = [
            r for r in io.rows(root / "manifests/samples.jsonl") if r["split"] == split
        ]
        if len(self.rows) != receipt["splits"].get(split, 0):
            raise ValueError("Split count mismatch")

    def __len__(self):
        return len(self.rows)

    def load(self, i):
        r = self.rows[i]
        if (
            r["split"] != self.split
            or r["dataset_version"] != self.version
            or r["path"] != f"{self.split}/{r['class_name']}/{r['sample_id']}.png"
        ):
            raise ValueError("Inconsistent sample identity or split")
        image = cv2.cvtColor(io.image(io.sample_path(self.root, r)), cv2.COLOR_BGR2RGB)
        if fingerprint(image) != r["fingerprint"]:
            raise ValueError("RGB content differs from verified manifest")
        return image

    def mask(self, i):
        return coverage(self.rows[i])

    def transform(self, i, image, epoch=0, view=0, config=None):
        r = self.rows[i]
        if r["split"] != self.split:
            raise ValueError("Split changed")
        hold = self.plan.protocol == "style" and r["style"] == STYLES[-1]
        return augment(
            image,
            r["class_id"],
            r["sample_id"],
            self.split,
            version=self.version,
            seed=self.seed,
            epoch=epoch,
            view=view,
            config=config or self.config,
            held_out=hold,
            real=r["generation_method"] != "legal-replay-procedural-v1",
            mask=self.mask(i) if self.split == "train" else None,
        )

    def item(self, i, epoch=0, view=0, layout="CHW"):
        result = self.transform(i, self.load(i), epoch, view)
        return self.norm.apply(result.image, layout), np.int64(result.class_id)

    def __getitem__(self, i):
        return self.item(i)

    def order(self, epoch=0, shuffle=None):
        if shuffle is None:
            shuffle = self.split == "train"
        order = np.arange(len(self))
        if shuffle:
            key = derive(self.seed, self.version, "order/" + self.split, epoch)
            np.random.default_rng(key).shuffle(order)
        return order

    def batches(
        self,
        batch_size=32,
        *,
        epoch=0,
        view=0,
        layout="CHW",
        shuffle=None,
        drop_last=False,
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Positive batch size required")
        order = self.order(epoch, shuffle)
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            if drop_last and len(ids) < batch_size:
                break
            items = [self.item(i, epoch, view, layout) for i in ids]
            yield (
                np.stack([x for x, _ in items]),
                np.array([y for _, y in items], np.int64),
            )
