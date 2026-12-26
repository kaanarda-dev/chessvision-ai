"""Local, training-only inspector and side-by-side contact sheets."""

import json
from textwrap import wrap
from uuid import uuid4

import cv2

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

from .models import NAMES
from .presets import preset
from .validation import clipped

WINDOW = "ChessVision AI | Augmentation Inspector"


def tile(card, rgb, x, y, n):
    card[y : y + n, x : x + n] = cv2.resize(
        rgb[:, :, ::-1], (n, n), interpolation=cv2.INTER_NEAREST
    )


def trace(result):
    return json.dumps(
        dict(
            operations=result.operations,
            skipped=result.skipped,
            rejected=result.rejected,
            retention=result.retention,
            border_method=result.border_method,
        ),
        default=float,
    )


def gallery(data, epoch=0, path=None):
    if data.split != "train":
        raise ValueError("Gallery requires training samples")
    overview = panel(1164, 1040)
    label(overview, "ChessVision AI", 22, 42, 0.85, WHITE, 2)
    label(overview, "TRAINING VIEWS    /    EPOCH " + str(epoch), 362, 41, 0.57, MINT)
    configs = [preset(k, path) for k in NAMES]
    for j, k in enumerate(NAMES):
        label(overview, k.upper(), 223 + j * 136, 86, 0.48, MUTED)
    log = []
    for item in CLASSES:
        ids = [i for i, r in enumerate(data.rows) if r["class_id"] == item.id]
        if not ids:
            continue
        ids.sort(key=lambda i: data.rows[i]["style"])
        y = 104 + 80 * item.id
        label(overview, f"{item.id:02}  {item.name}", 16, y + 40, 0.51, WHITE)
        card = panel(714, 1032)
        label(card, f"{item.id:02}    {item.name}", 22, 44, 0.82, WHITE, 2)
        label(card, "TRAIN    /    ORIGINAL + FIVE PRESETS", 435, 43, 0.55, MINT)
        for j, k in enumerate(NAMES):
            label(
                card, "ORIGINAL" if not j else k.upper(), 23 + j * 169, 95, 0.52, MUTED
            )
        for row, i in enumerate(ids[:: max(1, len(ids) // 4)][:4]):
            rgb = data.load(i)
            for j, cfg in enumerate(configs):
                # Select a changed illustration where possible. The experiment
                # itself counts every view, including unchanged and fallback.
                for v in range(8):
                    res = data.transform(i, rgb, epoch, v, cfg)
                    if not j or res.status == "augmented":
                        break
                tile(card, res.image, 24 + j * 169, 113 + row * 148, 128)
                if not row:
                    tile(overview, res.image, 232 + j * 136, y, 68)
                log.append(
                    dict(
                        sample=data.rows[i]["sample_id"],
                        preset=cfg.name,
                        view=v,
                        seed=res.seed,
                        status=res.status,
                        trace=trace(res),
                    )
                )
        io.save_image(data.output / "gallery" / f"{item.name}.png", card)
    io.save_image(data.output / "gallery/overview.png", overview)
    io.write(
        data.output / "gallery/views.json",
        dict(epoch=epoch, seed=data.seed, version=data.version, views=log),
    )
    return len(log)


class Viewer:
    def __init__(self, data, epoch=0, path=None, count=None):
        if data.split != "train" or not len(data):
            raise ValueError("Expected training samples")
        self.data = data
        self.epoch = epoch
        self.path = path
        self.count = count
        self.reset()

    def reset(self):
        self.config = self.data.config
        self.cls = -1
        self.meta = False
        self.select()

    def select(self):
        self.indices = [
            i
            for i, r in enumerate(self.data.rows)
            if self.cls < 0 or r["class_id"] == self.cls
        ]
        # Start on an occupied square without hiding any of the empty examples.
        if self.cls < 0:
            self.indices.sort(key=lambda i: not self.data.rows[i]["class_id"])
        self.indices = self.indices[: self.count]
        self.index = self.view = 0

    def key(self, key):
        if key in ("q", "\x1b"):
            return False
        if key == "r":
            self.reset()
        elif key == "m":
            self.meta = not self.meta
        elif key == " ":
            self.view += 1
        elif key in ("a", "n"):
            self.index = (self.index + (1 if key == "n" else -1)) % len(self.indices)
            self.view = 0
        elif key == "c":
            self.cls = (self.cls + 2) % 14 - 1
            self.select()
        elif key in "123456" and key:
            self.config = preset(NAMES[int(key) - 1], self.path)
        elif key == "s":
            io.save_image(
                self.data.output / "saved" / f"view_{uuid4().hex}.png", self.draw()
            )
        return True

    def draw(self):
        i = self.indices[self.index]
        row = self.data.rows[i]
        x = self.data.load(i)
        r = self.data.transform(i, x, self.epoch, self.view, self.config)
        card = panel(746, 1120)
        label(card, "ChessVision AI", 25, 43, 0.84, WHITE, 2)
        label(card, "AUGMENTATION    /    TRAIN", 293, 41, 0.56, MINT)
        label(card, f"{self.index + 1} of {len(self.indices)}", 934, 41, 0.56, MUTED)
        for j, key in enumerate(NAMES):
            left = 22 + 181 * j
            active = key == self.config.name
            cv2.rectangle(
                card, (left, 64), (left + 170, 104), MINT if active else PANEL, -1
            )
            label(
                card,
                f"{j + 1}   {key.upper()}",
                left + 11,
                90,
                0.5,
                (29, 23, 17) if active else WHITE,
            )
        label(
            card,
            f"{row['class_id']:02}   {row['class_name']}   /   {row['coordinate']}",
            25,
            145,
            0.7,
            WHITE,
            2,
        )
        label(
            card,
            f"{row['theme']}   /   {row['style']}   /   {row['orientation']}",
            427,
            144,
            0.55,
            MUTED,
        )
        label(card, "PASS   " + r.status.upper(), 844, 144, 0.55, MINT)
        if self.meta:
            for j, line in enumerate(wrap(json.dumps(row), 105)):
                label(card, line, 25, 185 + j * 24, 0.47, WHITE)
        else:
            delta = cv2.convertScaleAbs(cv2.absdiff(x, r.image), alpha=4)
            for j, (name, img) in enumerate(
                (
                    ("ORIGINAL", x),
                    ("AUGMENTED", r.image),
                    ("ABSOLUTE DIFFERENCE   x4", delta),
                )
            ):
                left = 26 + j * 364
                label(card, name, left, 179, 0.48, MUTED)
                tile(card, img, left, 191, 288)
                label(
                    card,
                    f"RGB avg {img.mean():.1f}    std {img.std():.1f}    "
                    f"clip {100 * clipped(img):.1f}%",
                    left,
                    503,
                    0.44,
                )
        label(
            card,
            f"Seed {self.data.seed}    /    Epoch {self.epoch}    /    "
            f"View {self.view}    /    RNG {r.seed}",
            25,
            544,
            0.53,
            MINT,
        )
        for j, line in enumerate(wrap(trace(r), 111)):
            label(card, line, 25, 574 + 22 * j, 0.45, WHITE)
        label(
            card,
            "A / N   Browse      SPACE   New view      C   Class      M   Metadata"
            "      R   Reset      S   Save      Q   Exit",
            24,
            717,
            0.5,
            MUTED,
        )
        return card


def inspect(data, epoch=0, path=None, count=None):
    viewer = Viewer(data, epoch, path, count)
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
