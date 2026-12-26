"""Keyboard-driven Model Inspector over training squares only."""

from uuid import uuid4

import cv2
import numpy as np
import torch

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

from ..models.registry import build_model
from ..models.summary import summarize
from .gradients import overfit
from .visualization import (
    BLOCKS,
    RANDOM,
    SANITY,
    activations,
    gallery,
    kernel_card,
    output_rows,
    paste,
    scaled,
)

WINDOW = "ChessVision AI | Model Inspector"
VIEWS = ("BLOCK 1", "BLOCK 2", "BLOCK 3", "BLOCK 4", "KERNELS", "POOLING", "OUTPUT")
VIEWS += ("LAYERS",)


class Inspector:
    def __init__(self, source, config, device, weights="random"):
        if source.split != "train" or not len(source):
            raise ValueError("The inspector requires training samples")
        self.source = source
        self.config = config
        self.device = torch.device(device)
        self.models = {
            "random": build_model(config.model, config.experiment.seed)
            .to(self.device)
            .eval()
        }
        self.info = summarize(self.models["random"])
        self.indices = sorted(
            range(len(source)), key=lambda i: not source.rows[i]["class_id"]
        )
        self.index = self.view = 0
        self.weights = "random"
        if weights == "sanity":
            self.toggle()

    @property
    def model(self):
        return self.models[self.weights]

    @property
    def note(self):
        return RANDOM if self.weights == "random" else SANITY

    def toggle(self):
        """Fit the temporary model on first use. It exists only in this process."""
        if self.weights == "sanity":
            self.weights = "random"
            return
        if "sanity" not in self.models:
            _, model = overfit(self.config, self.device, self.source)
            self.models["sanity"] = model
        self.weights = "sanity"

    def next_class(self):
        current = self.source.rows[self.indices[self.index]]["class_id"]
        for offset in range(1, len(CLASSES) + 1):
            wanted = (current + offset) % len(CLASSES)
            for position, i in enumerate(self.indices):
                if self.source.rows[i]["class_id"] == wanted:
                    self.index = position
                    return

    def key(self, key):
        if key in ("q", "\x1b"):
            return False
        if key and key in "12345678":
            self.view = int(key) - 1
        elif key in ("a", "n"):
            step = 1 if key == "n" else -1
            self.index = (self.index + step) % len(self.indices)
        elif key == "c":
            self.next_class()
        elif key == "w":
            self.toggle()
        elif key == "s":
            path = self.source.output.parent.parent / "model_runs" / "saved"
            io.save_image(path / f"model_{uuid4().hex}.png", self.draw())
        return True

    def draw(self):
        i = self.indices[self.index]
        row = self.source.rows[i]
        rgb = self.source.load(i)
        tensor = torch.from_numpy(self.source.norm.apply(rgb))
        features, logits, probabilities = activations(self.model, tensor)
        card = panel(790, 1240)
        label(card, "ChessVision AI", 24, 42, 0.84, WHITE, 2)
        label(card, "MODEL INSPECTOR    /    TRAIN", 292, 40, 0.55, MINT)
        label(card, f"{self.index + 1} of {len(self.indices)}", 1060, 40, 0.5, MUTED)
        for j, name in enumerate(VIEWS):
            x = 24 + 150 * j
            active = j == self.view
            cv2.rectangle(card, (x, 60), (x + 142, 96), MINT if active else PANEL, -1)
            ink = (29, 23, 17) if active else WHITE
            label(card, f"{j + 1}  {name}", x + 9, 84, 0.45, ink)
        label(card, self.note, 24, 126, 0.52, MINT)
        label(card, f"{row['class_id']:02}  {row['class_name']}", 24, 160, 0.6)
        paste(card, rgb[:, :, ::-1], 24, 174, 192)
        for c, name in enumerate("RGB"):
            y = 396 + c * 108
            label(card, name, 24, y + 50, 0.6, MUTED)
            paste(card, rgb[:, :, c], 54, y, 98)
        gpu = self.device.type == "cuda"
        lines = [
            f"Device   {torch.cuda.get_device_name() if gpu else 'CPU'}",
            f"Input    1 x 3 x 64 x 64 float32    Output   1 x {len(logits)}",
            f"Params   {self.info['parameters']:,}",
        ]
        label(card, "    ".join(lines), 24, 742, 0.44, MUTED)
        self.content(card, features, logits, probabilities, row["class_id"])
        label(
            card,
            "A / N  Browse     C  Next class     1-8  View     W  Weights"
            "     S  Save     Q  Exit",
            24,
            772,
            0.5,
            MUTED,
        )
        return card

    def content(self, card, features, logits, probabilities, truth):
        x, y = 262, 178
        if self.view < 4:
            name = BLOCKS[self.view]
            maps = features[name]
            size = "x".join(map(str, maps.shape))
            label(card, f"{name} output  {size}, first 32 channels", x, 160, 0.52)
            gallery(card, maps[:32], x, y, 8, 115)
        elif self.view == 4:
            kernels = kernel_card(self.model, self.note)
            card[y - 30 : y - 30 + kernels.shape[0], x : x + kernels.shape[1]] = kernels
        elif self.view == 5:
            before, after = features["block1.relu2"], features["block1"]
            label(card, "block1 before pooling  64 x 64", x, 160, 0.5)
            gallery(card, before[:12], x, y, 6, 74)
            label(card, "block1 after MaxPool2d  32 x 32", x, 360, 0.5)
            gallery(card, after[:12], x, 372, 6, 74)
            label(card, "global average, 256 values", x + 520, 160, 0.5)
            pooled = features["pool"].ravel()
            side = int(np.ceil(len(pooled) ** 0.5))
            grid = np.zeros(side * side, np.float32)
            grid[: len(pooled)] = pooled
            paste(card, scaled(grid.reshape(side, side)), x + 520, y, 320)
        elif self.view == 6:
            label(card, "Diagnostic output. Not evidence of accuracy.", x, 160, 0.52)
            output_rows(card, logits, probabilities, x, 206, truth)
        else:
            label(card, "LAYER", x, 160, 0.42, MUTED)
            label(card, "OUTPUT", x + 260, 160, 0.42, MUTED)
            label(card, "PARAMETERS", x + 460, 160, 0.42, MUTED)
            for j, r in enumerate(self.info["layers"]):
                line = 178 + j * 17
                label(card, f"{r['name']}  {r['type']}", x, line, 0.38)
                label(card, " x ".join(map(str, r["output"])), x + 260, line, 0.38)
                label(card, f"{r['parameters']:,}", x + 460, line, 0.38)


def inspect(source, config, device, weights="random"):
    """Open the window. No screen capture is involved."""
    viewer = Inspector(source, config, device, weights)
    try:
        redraw = True
        while True:
            if redraw:
                cv2.imshow(WINDOW, viewer.draw())
            code = cv2.waitKey(50)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            redraw = code != -1
            if redraw and not viewer.key(chr(code & 255).lower()):
                break
    finally:
        cv2.destroyAllWindows()
