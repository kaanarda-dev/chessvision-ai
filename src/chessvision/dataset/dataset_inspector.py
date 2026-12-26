"""Keyboard-driven inspector for an explicitly selected local dataset."""

import json
from pathlib import Path
from textwrap import wrap

import cv2

from chessvision.processing.image_converter import Image
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

from . import manifest as io
from .classes import CLASSES
from .models import SPLITS
from .piece_assets import STYLES
from .statistics import panel, preview, representative
from .themes import THEMES

WINDOW = "ChessVision AI | Dataset inspector"
OPTIONS = {
    "c": ("class_name", [c.name for c in CLASSES]),
    "s": ("split", list(SPLITS)),
    "t": ("theme", list(THEMES)),
    "y": ("style", list(STYLES)),
}


class Inspector:
    def __init__(self, root: Path):
        self.root = root
        self.samples = io.rows(root / "manifests" / "samples.jsonl")
        self.by_id = {r["sample_id"]: r for r in self.samples}
        self.filters = dict.fromkeys(OPTIONS, 0)
        self.counts = io.read(root / "reports" / "summary.json")["counts"]["class_name"]
        self.flag_path = root / "reports" / "flags.json"
        self.flags = io.read(self.flag_path) if self.flag_path.exists() else []
        self.pairs = io.read(root / "reports" / "leakage_report.json")["review_pairs"]
        self.duplicates = False
        self.meta = False
        self.refresh()

    def refresh(self) -> None:
        self.index = 0
        self.matches = []
        self.selected = {
            field: ([None] + values)[self.filters[key]]
            for key, (field, values) in OPTIONS.items()
        }

        def keep(row):
            return all(not v or row[k] == v for k, v in self.selected.items())

        if self.duplicates:
            for a, b in self.pairs:
                if keep(self.by_id[a]):
                    self.matches.append((self.by_id[a], self.by_id[b]))
                elif keep(self.by_id[b]):
                    self.matches.append((self.by_id[b], self.by_id[a]))
        else:
            self.matches = [(r, None) for r in self.samples if keep(r)]
        self.reps = representative([r for r, _ in self.matches], 10)

    def key(self, key: str) -> bool:
        if key in ("q", "\x1b"):
            return False
        if key in OPTIONS:
            self.filters[key] = (self.filters[key] + 1) % (1 + len(OPTIONS[key][1]))
            self.refresh()
        elif key in ("r", "d"):
            self.duplicates = key == "d" and not self.duplicates
            if key == "r":
                self.filters = dict.fromkeys(OPTIONS, 0)
            self.refresh()
        elif key == "m":
            self.meta = not self.meta
        elif self.matches and key in ("a", "n", " "):
            self.index = (self.index + (-1 if key == "a" else 1)) % len(self.matches)
        elif self.matches and key == "f":
            sid = self.matches[self.index][0]["sample_id"]
            if sid in self.flags:
                self.flags.remove(sid)
            else:
                self.flags.append(sid)
            report = self.root / "reports" / "quality_report.json"
            quality = io.read(report)
            quality.update(training_ready=False, status="Manual review: revalidate")
            io.write(report, quality)
            io.write(self.flag_path, self.flags)
        return True

    def draw(self) -> Image:
        card = panel(736, 1160)
        label(card, "ChessVision AI", 26, 44, 0.84, WHITE, 2)
        label(card, "DATASET INSPECTOR", 272, 42, 0.6, MINT)
        label(
            card,
            f"{len(self.samples)} samples    /    {len(self.flags)} flagged",
            860,
            42,
            0.54,
            MUTED,
        )
        for i, (key, (field, _)) in enumerate(OPTIONS.items()):
            x = 24 + 283 * i
            cv2.rectangle(card, (x, 72), (x + 264, 118), PANEL, -1)
            label(card, key.upper(), x + 13, 102, 0.57, MINT, 2)
            label(
                card,
                str(
                    self.selected[field]
                    or {
                        "class_name": "All classes",
                        "split": "All splits",
                        "theme": "All themes",
                        "style": "All styles",
                    }[field]
                ),
                x + 48,
                102,
                0.56,
                WHITE,
            )
        label(card, "CLASS TOTALS", 26, 159, 0.53, MUTED)
        for i, c in enumerate(CLASSES):
            y = 196 + 33 * i
            label(card, c.name, 26, y, 0.51, WHITE)
            label(card, str(self.counts.get(c.name, 0)), 208, y, 0.5, MINT)
        if self.matches:
            row, other = self.matches[self.index]
            self._details(card, row, other)
        else:
            label(card, "No matches. Press R to clear filters.", 320, 310, 0.85, MUTED)
        label(
            card,
            "A / N   Browse      M   Metadata      D   Similar pairs      "
            "F   Flag      R   Reset      Q   Exit",
            26,
            706,
            0.56,
            MUTED,
        )
        return card

    def _details(self, card: Image, row: dict, other: dict | None) -> None:
        label(
            card,
            f"{row['class_name']}   /   {row['coordinate']}",
            290,
            163,
            0.74,
            WHITE,
            2,
        )
        count = f"{self.index + 1} of {len(self.matches)}"
        label(card, count, 946, 160, 0.56, MINT)
        if row["sample_id"] in self.flags:
            label(card, "FLAGGED", 755, 160, 0.55, (80, 156, 255))
        if self.meta:
            text = json.dumps(row, ensure_ascii=True, indent=None)
            for i, line in enumerate(wrap(text, 94)):
                label(card, line, 290, 199 + i * 25, 0.44, WHITE)
            return
        card[192:512, 290:610] = preview(self.root, row, 320)
        if other:
            card[192:512, 686:1006] = preview(self.root, other, 320)
            label(
                card,
                "Compare: " + other["split"] + " / " + other["coordinate"],
                686,
                539,
                0.54,
                WHITE,
            )
        else:
            for i, k in enumerate(
                (
                    "split",
                    "theme",
                    "style",
                    "orientation",
                    "resolution",
                    "seed",
                    "board_id",
                    "game_id",
                )
            ):
                y = 215 + i * 36
                label(card, k.upper(), 654, y, 0.47, MUTED)
                label(card, str(row[k]), 798, y, 0.51, WHITE)
        label(
            card,
            f"{row['split']}    /    {row['theme']}    /    {row['style']}",
            290,
            539,
            0.5,
            MINT,
        )
        for j, r in enumerate(self.reps):
            x = 290 + j * 84
            card[578:646, x : x + 68] = preview(self.root, r, 68)


def inspect(root: Path) -> None:
    """Open the local inspector without any screen acquisition."""
    viewer = Inspector(root)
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
