"""Training view of an export. Prepared for Phase 8.4.2, trains nothing."""

from pathlib import Path

import cv2
import numpy as np

from chessvision.augmentation.loader import Normalizer
from chessvision.augmentation.pipeline import augment
from chessvision.augmentation.reproducibility import derive
from chessvision.dataset import manifest as io

from .export import verify
from .settings import Augmentation
from .squares import place


class SpecialistData:
    """Deterministic for (seed, version, sample, epoch). RGB uint8 squares."""

    def __init__(
        self,
        folder: Path,
        split: str = "train",
        *,
        augmentation: Augmentation | None = None,
        seed: int = 42,
        final_evaluation: bool = False,
    ):
        if split == "test" and not final_evaluation:
            raise ValueError("The test part is reserved for the final measurement")
        self.info = verify(folder)
        self.folder, self.split, self.seed, self.epoch = folder, split, seed, 0
        self.rows = io.rows(folder / f"manifests/{split}.jsonl")
        self.normalizer = Normalizer(
            self.info["normalization"]["mean"], self.info["normalization"]["std"]
        )
        self.augmentation = augmentation if split == "train" else None
        self.mattes = {}
        for name in self.info["mattes"]:
            data = (folder / f"manifests/mattes/{name}.png").read_bytes()
            bgra = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            self.mattes[name] = bgra[:, :, [2, 1, 0, 3]]
        self.colors = io.read(folder / "manifests/square_colors.json")
        self.highlights = io.read(folder / "manifests/highlights.json")

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def original(self, index: int) -> np.ndarray:
        path = io.sample_path(self.folder, self.rows[index])
        return io.image(path)[:, :, ::-1].copy()

    def swapped(self, image, row, rng) -> tuple[np.ndarray, str | None]:
        """Same piece on the other square color, or on a measured highlight."""
        cfg, name = self.augmentation, row["class_name"]
        choice = rng.random()
        if row["highlighted"] or (name != "empty" and name not in self.mattes):
            return image, None
        if choice < cfg.background_swap and name != "empty":
            tone = "dark" if row["tone"] == "light" else "light"
            if tone in self.colors:
                return place(self.mattes[name], self.colors[tone]), f"on {tone}"
        elif choice < cfg.background_swap + cfg.highlight_swap:
            options = self.highlights.get(row["tone"], [])
            if options:
                color = options[int(rng.integers(len(options)))]
                if name == "empty":
                    return np.full_like(image, color), "highlight"
                return place(self.mattes[name], color), "highlight"
        return image, None

    def view(self, index: int) -> tuple[np.ndarray, int, dict]:
        """RGB square, class ID and the applied steps."""
        row, image = self.rows[index], self.original(index)
        if self.augmentation is None:
            return image, row["class_id"], {}
        version, sample = self.info["version"], row["sample_id"]
        rng = np.random.default_rng(derive(self.seed, version, sample, self.epoch, 1))
        image, swap = self.swapped(image, row, rng)
        found = augment(
            image,
            row["class_id"],
            sample,
            "train",
            version=version,
            seed=self.seed,
            epoch=self.epoch,
            config=self.augmentation.config(),
        )
        steps = dict(found.operations)
        if swap:
            steps["swap"] = swap
        return found.image, row["class_id"], steps

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        """Normalized CHW float32 and class ID."""
        image, class_id, _ = self.view(index)
        return self.normalizer.apply(image), class_id
