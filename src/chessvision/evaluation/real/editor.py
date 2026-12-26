"""Interactive review of boundaries and labels. It never shows predictions."""

from pathlib import Path

import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.processing.image_converter import Image
from chessvision.visualization.render import MINT, MUTED, WHITE, label

from .annotation import (
    AMBIGUOUS,
    CATEGORIES,
    START,
    board_labels,
    check,
    complete,
    load,
    overhang,
    overlay,
    review,
    save,
)
from .importer import read_image

WINDOW = "ChessVision AI - Annotation Editor"
LEFT, TOP, SIZE = 24, 96, 600
CORNERS = ("top left", "top right", "bottom right", "bottom left")
MOVES = dict(i=(0, -1), k=(0, 1), j=(-1, 0), l=(1, 0))
LETTERS = {c.symbol: c.name for c in CLASSES if c.symbol} | {
    ".": "empty",
    "?": AMBIGUOUS,
}


class Editor:
    """BOUNDARY mode moves corners. LABEL mode types FEN letters."""

    def __init__(self, root: Path, reviewer: str):
        self.root, self.reviewer = root, reviewer
        self.records = load(root)
        self.frozen = (root / "frozen.json").is_file()
        self.index = self.corner = self.square = 0
        self.labels = False
        self.message = "Frozen reference, read only" if self.frozen else ""
        self.opened()

    @property
    def row(self) -> dict:
        return self.records[self.index]

    def opened(self) -> None:
        self.image = read_image(self.root / self.row["path"])
        # Every corner has to be looked at again before a record is accepted.
        self.seen = {0} if self.row["status"] == "pending" else {0, 1, 2, 3}
        self.corner = self.square = 0

    def _change(self, **values) -> None:
        if self.frozen:
            self.message = "Frozen reference, read only"
            return
        # A changed record has to be accepted again.
        review(self.records, self.row["id"], self.reviewer, status="pending", **values)
        self.message = "Changed, not accepted yet"

    def move(self, dx: int, dy: int) -> None:
        x, y, w, h = self.row["box"]
        if self.corner in (0, 3):
            x, w = x + dx, w - dx
        else:
            w += dx
        if self.corner in (0, 1):
            y, h = y + dy, h - dy
        else:
            h += dy
        if min(w, h) >= 16 * self.row["cells"]:
            self._change(box=[x, y, w, h])

    def accept(self) -> None:
        if self.frozen:
            return
        if self.seen != {0, 1, 2, 3}:
            self.message = "Look at all four corners first (keys 1 to 4)"
            return
        trial = dict(self.row, status="accepted", reviewer=self.reviewer)
        try:
            check(trial)
        except ValueError as exc:
            self.message = str(exc)
            return
        self.row.update(trial)
        self.message = "Accepted"
        save(self.root, self.records)

    def key(self, key: str) -> bool:
        """Return False when the window should close."""
        if key == "\x1b":
            if not self.frozen:
                save(self.root, self.records)
            return False
        if key == "\t":
            self.labels = not self.labels
        elif self.labels:
            if key in LETTERS:
                labels = list(self.row["labels"])
                labels[self.square] = LETTERS[key]
                self._change(labels=labels)
                self.square = (self.square + 1) % len(labels)
        elif key == "q":
            return self.key("\x1b")
        elif key in "na":
            step = 1 if key == "n" else -1
            self.index = (self.index + step) % len(self.records)
            self.message = ""
            self.opened()
        elif key in "1234":
            self.corner = int(key) - 1
            self.seen.add(self.corner)
        elif key.lower() in MOVES:
            step = 5 if key.isupper() else 1
            self.move(*(step * v for v in MOVES[key.lower()]))
        elif key == "o":
            turned = "black" if self.row["orientation"] == "white" else "white"
            self._change(orientation=turned, labels=self.row["labels"][::-1])
        elif key == "s" and self.row["cells"] == 8:
            self._change(labels=board_labels(START, self.row["orientation"]))
        elif key == "c":
            names = CATEGORIES[self.row["kind"]]
            old = self.row["category"]
            at = names.index(old) + 1 if old in names else 0
            self._change(category=names[at % len(names)])
        elif key == "v":
            self.accept()
        elif key == "x" and not self.frozen:
            review(
                self.records,
                self.row["id"],
                self.reviewer,
                status="excluded",
                note=self.row["note"] or "excluded during manual review",
            )
            self.message = "Excluded"
        return True

    def click(self, x: int, y: int) -> bool:
        if not (LEFT <= x < LEFT + SIZE and TOP <= y < TOP + SIZE):
            return False
        n = self.row["cells"]
        padded, box = complete(self.image, self.row["box"])
        scale = SIZE / max(padded.shape[:2])
        col = int(((x - LEFT) / scale - box[0]) * n // box[2])
        line = int(((y - TOP) / scale - box[1]) * n // box[3])
        if 0 <= col < n and 0 <= line < n:
            self.square = line * n + col
            return True
        return False

    def zoom(self, corner: int, size=132, reach=11) -> Image:
        """Enlarged pixels around one corner of the reference box."""
        x, y, w, h = self.row["box"]
        cx = x + (w if corner in (1, 2) else 0)
        cy = y + (h if corner in (2, 3) else 0)
        height, width = self.image.shape[:2]
        out = np.full((2 * reach, 2 * reach, 3), 90, np.uint8)
        for i in range(2 * reach):
            for j in range(2 * reach):
                a, b = cy - reach + i, cx - reach + j
                if 0 <= a < height and 0 <= b < width:
                    out[i, j] = self.image[a, b]
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_NEAREST)
        middle = size // 2
        cv2.line(out, (middle, 0), (middle, size), (40, 40, 255), 1)
        cv2.line(out, (0, middle), (size, middle), (40, 40, 255), 1)
        return out

    def draw(self) -> Image:
        card = panel(760, 1180)
        row = self.row
        label(card, "ANNOTATION EDITOR", 24, 36, 0.7, WHITE, 2)
        mode = "LABELS" if self.labels else "BOUNDARY"
        label(card, f"{row['id']}   {mode} MODE   {row['status'].upper()}", 24, 72, 0.6)
        padded, box = complete(self.image, row["box"])
        shown = overlay(padded, box, row["cells"])
        scale = SIZE / max(shown.shape[:2])
        shown = cv2.resize(
            shown, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        shown = shown[:SIZE, :SIZE]
        card[TOP : TOP + shown.shape[0], LEFT : LEFT + shown.shape[1]] = shown
        n = row["cells"]
        ux, uy = box[2] * scale / n, box[3] * scale / n
        for i, name in enumerate(row["labels"]):
            r, c = divmod(i, n)
            x = LEFT + round(box[0] * scale + c * ux)
            y = TOP + round(box[1] * scale + r * uy)
            if self.labels and i == self.square:
                cv2.rectangle(
                    card, (x, y), (x + round(ux), y + round(uy)), (0, 200, 255), 3
                )
            symbol = next((s for s, v in LETTERS.items() if v == name), "?")
            if symbol != ".":
                cv2.rectangle(card, (x + 2, y + 2), (x + 22, y + 24), (30, 30, 30), -1)
                label(card, symbol, x + 5, y + 19, 0.55, MINT)
        for i, name in enumerate(CORNERS):
            x, y = 660 + (i in (1, 2)) * 160, 120 + (i in (2, 3)) * 176
            card[y : y + 132, x : x + 132] = self.zoom(i)
            shade = MINT if i == self.corner else MUTED
            seen = "seen" if i in self.seen else "not seen"
            label(card, f"{i + 1} {name}, {seen}", x, y - 8, 0.38, shade)
        lines = (
            ("BOX x y w h", str(row["box"])),
            ("CUT OFF l t r b", str(overhang(row["box"], row["width"], row["height"]))),
            ("ORIENTATION", row["orientation"]),
            ("CATEGORY", row["category"] or "-"),
            ("GROUP / STYLE", f"{row['group']} / {row['style_id']}"),
            ("THEME", row["theme_id"]),
            ("NOTE", row["note"][:46]),
        )
        for i, (title, value) in enumerate(lines):
            label(card, title, 660, 482 + 26 * i, 0.42, MUTED)
            label(card, value, 800, 482 + 26 * i, 0.46)
        label(card, self.message, 660, 680, 0.5, MINT)
        text = (
            "FEN letter  Set label    .  Empty    ?  Ambiguous    Click  Select"
            "    TAB  Boundary    ESC  Save, exit"
            if self.labels
            else "N/A Image  1-4 Corner  I/J/K/L Move (Shift 5)  S Start position"
            "  O Turn  C Category  V Accept  X Exclude  TAB Labels  Q Save, exit"
        )
        label(card, text, 24, 736, 0.44, MUTED)
        return card


def edit(root: Path, reviewer: str) -> None:
    from .window import loop

    loop(WINDOW, Editor(root, reviewer), lower=False)
