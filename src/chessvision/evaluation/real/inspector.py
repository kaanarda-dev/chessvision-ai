"""ChessVision AI — Real World Evaluation viewer. No capture, no inference."""

from functools import lru_cache
from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.processing.image_converter import Image
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

from ..board_view import BAD, GOOD, square_at
from .analysis import RealResults
from .annotation import board_squares, reference_squares
from .importer import read_image
from .views import confidence_board, crop, drawn, frames, letter, small
from .window import loop

WINDOW = "ChessVision AI - Real World Evaluation"
SIZE = 448
LEFT, MIDDLE, TOP, DETAIL = 24, 496, 178, 968
VIEWS = ("boards", "pieces", "backgrounds")


class Inspector:
    def __init__(self, folder: Path):
        self.found = RealResults(folder)
        self.model = self.found.models[-1]
        self.view = "boards"
        self.automatic = self.grid = self.incorrect = False
        self.confidence = self.metadata = False
        self.overlay = True
        self.index = self.square = 0
        self.crop = lru_cache(maxsize=48)(self._crop)
        self.squares = lru_cache(maxsize=48)(self._squares)
        self.refresh()

    @property
    def name(self) -> str:
        """Stored result set that belongs to the current view."""
        if self.view != "boards":
            return self.view
        return "automatic" if self.automatic else "reference"

    @property
    def row(self) -> dict | None:
        return self.matches[self.index] if self.matches else None

    def _crop(self, identifier: str, automatic: bool) -> Image:
        row = self.found.records[identifier]
        box = self.found.detections[identifier]["box"] if automatic else row["box"]
        return crop(self.found, row, box, SIZE)

    def _squares(self, identifier: str, automatic: bool) -> np.ndarray:
        row = self.found.records[identifier]
        if not automatic:
            return reference_squares(self.found.root, row)
        image = read_image(self.found.root / row["path"])
        box = self.found.detections[identifier]["box"]
        return board_squares(image, box, row["orientation"])

    def refresh(self) -> None:
        """Failed detections stay in the list, they are part of the result."""
        base = "reference" if self.view == "boards" else self.view
        self.matches = []
        for row in self.found.rows[base]:
            one = self.found.one(self.model, self.name, row["id"])
            wrong = one is None or ((one[1].argmax(-1) != one[0]) & (one[0] >= 0)).any()
            if wrong or not self.incorrect:
                self.matches.append(row)
        self.index = min(self.index, max(len(self.matches) - 1, 0))
        self.square = min(self.square, 63 if self.view == "boards" else 8)

    def key(self, key: str) -> bool:
        """Return False when the window should close."""
        if key in ("q", "\x1b"):
            return False
        kept = self.row["id"] if self.row else None
        if key in "an" and self.matches:
            step = 1 if key == "n" else -1
            self.index = (self.index + step) % len(self.matches)
            return True
        if key in "123" and int(key) <= len(self.found.models):
            self.model = self.found.models[int(key) - 1]
        elif key == "b":
            self.automatic = not self.automatic
        elif key == "f":
            self.incorrect = not self.incorrect
        elif key == "v":
            present = [v for v in VIEWS if v == "boards" or self.found.rows[v]]
            self.view = present[(present.index(self.view) + 1) % len(present)]
            self.index = self.square = 0
        elif key in "gcpm":
            field = dict(g="grid", c="confidence", p="overlay", m="metadata")[key]
            setattr(self, field, not getattr(self, field))
            return True
        elif key == "x" and self.row:
            one = self.found.one(self.model, self.name, self.row["id"])
            if one is not None:
                marks = np.flatnonzero((one[1].argmax(-1) != one[0]) & (one[0] >= 0))
                later = marks[marks > self.square]
                if len(marks):
                    self.square = int(later[0] if len(later) else marks[0])
            return True
        else:
            return True
        self.refresh()
        ids = [r["id"] for r in self.matches]
        if kept in ids:
            self.index = ids.index(kept)
        return True

    def click(self, x: int, y: int) -> bool:
        n = 8 if self.view == "boards" else 3
        for left in (LEFT, MIDDLE):
            if left <= x < left + SIZE and TOP <= y < TOP + SIZE:
                self.square = (y - TOP) * n // SIZE * n + (x - left) * n // SIZE
                return True
        return False

    def draw(self) -> Image:
        card = panel(760, 1330)
        label(card, "ChessVision AI", 24, 40, 0.8, WHITE, 2)
        label(card, "REAL WORLD EVALUATION", 250, 38, 0.56, MINT)
        spec = self.found.protocol["models"][self.model]
        boundary = "automatic detector" if self.automatic else "verified reference"
        cells = (
            ("1-3 MODEL", f"{self.model} ({spec['augmentation'].upper()})"),
            ("V VIEW", self.view),
            ("B BOUNDARY", boundary if self.view == "boards" else "verified reference"),
            ("F SQUARES", "incorrect only" if self.incorrect else "all"),
        )
        x = 24
        for (title, value), width in zip(cells, (190, 190, 250, 200), strict=True):
            cv2.rectangle(card, (x, 58), (x + width, 106), PANEL, -1)
            label(card, title, x + 10, 76, 0.38, MINT)
            label(card, value, x + 10, 97, 0.48)
            x += width + 12
        label(card, self._headline(), 24, 135, 0.5)
        if self.row is None:
            label(card, "No matching image. Press F.", 380, 380, 0.8, MUTED)
        else:
            self._image(card, self.row)
        label(
            card,
            "N/A Next, previous   1-3 Model   V View   B Boundary   G Grid   "
            "F Incorrect only   P Overlay   C Confidence   M Metadata   "
            "X Next error   Click Select   Q Exit",
            24,
            738,
            0.44,
            MUTED,
        )
        return card

    def _headline(self) -> str:
        m = self.found.metrics[self.model]
        if self.view == "backgrounds":
            b = m["backgrounds"]
            return (
                f"Empty recall {100 * b['empty_recall']:.1f}%    "
                f"False occupancy {100 * b['false_occupancy_rate']:.1f}%    "
                f"({b['squares']} squares without duplicates)"
            )
        if self.view == "pieces":
            s = m["pieces"]["squares"]
            return (
                f"Occupied {100 * s['occupied_accuracy']:.1f}%    "
                f"Piece type {100 * s['piece_type_accuracy']:.1f}%    "
                "(valid and unusual 2D previews)"
            )
        if self.automatic:
            e = m["end_to_end"]
            return (
                f"End to end: detected {e['detected']}/{e['boards']}    "
                f"Occupied {100 * e['occupied_accuracy']:.1f}%    "
                f"Exact boards {e['exact']}/{e['boards']}"
            )
        s, b = m["reference"]["squares"], m["reference"]["boards"]
        return (
            f"Classifier only: occupied {100 * s['occupied_accuracy']:.1f}%    "
            f"Empty {100 * s['empty_accuracy']:.1f}%    "
            f"Exact boards {b['exact']}/{b['boards']}"
        )

    def _image(self, card: Image, row: dict) -> None:
        one = self.found.one(self.model, self.name, row["id"])
        automatic = self.view == "boards" and self.automatic
        if one is None:
            left = self.crop(row["id"], False)
            right = panel(SIZE, SIZE)
            label(right, "BOARD NOT DETECTED", 90, 200, 0.75, BAD, 2)
            reason = self.found.detections[row["id"]]["reason"]
            label(right, reason, 60, 240, 0.5, MUTED)
            errors = "64 squares counted as wrong"
        else:
            y, p = one
            z = p.argmax(-1)
            wrong = (z != y) & (y >= 0)
            errors = f"{int(wrong.sum())} errors"
            if self.view == "boards":
                left, right = self._board(row, y, p, wrong, automatic)
            else:
                args = (self.found, row, y, p, SIZE)
                left = small(*args, marks=self.overlay, selected=self.square)
                right = self._table(y, p)
        if self.grid:
            left = left.copy()
            n = row["cells"]
            for i in range(1, n):
                k = i * SIZE // n
                cv2.line(left, (k, 0), (k, SIZE), (40, 40, 255), 1)
                cv2.line(left, (0, k), (SIZE, k), (40, 40, 255), 1)
        card[TOP : TOP + SIZE, LEFT : LEFT + SIZE] = left
        card[TOP : TOP + SIZE, MIDDLE : MIDDLE + SIZE] = right
        label(card, "SCREENSHOT", LEFT, 168, 0.46, MUTED)
        title = "CONFIDENCE (%)" if self.confidence else "PREDICTION"
        label(card, title, MIDDLE, 168, 0.46, MUTED)
        label(
            card,
            f"{row['id']}   style {row['style_id'] or '-'}   theme {row['theme_id']}"
            f"   {errors}   image {self.index + 1} of {len(self.matches)}",
            LEFT,
            656,
            0.5,
        )
        parts = []
        for m in self.found.models:
            other = self.found.one(m, self.name, row["id"])
            if other is not None:
                bad = (other[1].argmax(-1) != other[0]) & (other[0] >= 0)
                parts.append(f"{m} {int(bad.sum())}")
        if parts:
            label(
                card, "ERRORS BY MODEL   " + "    ".join(parts), LEFT, 684, 0.48, MINT
            )
        if self.metadata:
            self._metadata(card, row)
        elif one is not None:
            self._square(card, row, automatic)

    def _board(self, row, y, p, wrong, automatic):
        image = self.crop(row["id"], automatic)
        marks = (wrong if self.incorrect else (y > 0) | wrong) & self.overlay
        left = frames(image, marks, wrong, self.square)
        right = (
            confidence_board(p.max(-1), wrong, SIZE)
            if self.confidence
            else drawn(p.argmax(-1), row, SIZE)
        )
        return left, frames(right, marks & wrong, wrong, self.square)

    def _table(self, y, p) -> Image:
        """Letters or confidence of nine squares."""
        out, unit = panel(SIZE, SIZE), SIZE // 3
        z = p.argmax(-1)
        for i in range(9):
            r, c = divmod(i, 3)
            a, b = c * unit, r * unit
            color = MUTED if y[i] < 0 else GOOD if z[i] == y[i] else BAD
            cv2.rectangle(out, (a + 3, b + 3), (a + unit - 4, b + unit - 4), color, 2)
            name = CLASSES[z[i]].name.replace("_", " ")
            text = f"{100 * p[i].max():.1f}%" if self.confidence else name
            label(out, text, a + 12, b + 60, 0.48)
            label(out, f"true {letter(y[i])}", a + 12, b + 90, 0.42, MUTED)
        r, c = divmod(self.square, 3)
        cv2.rectangle(
            out,
            (c * unit, r * unit),
            ((c + 1) * unit - 1, (r + 1) * unit - 1),
            (0, 200, 255),
            2,
        )
        return out

    def _metadata(self, card: Image, row: dict) -> None:
        label(card, "METADATA", DETAIL, 168, 0.46, MUTED)
        d = self.found.detections.get(row["id"], {})
        n = row["cells"]
        letters = "".join(letter(i) for i in self._truth(row))
        lines = [
            ("FILE", row["filename"].encode("ascii", "replace").decode()),
            ("SIZE", f"{row['width']} x {row['height']} px"),
            ("KIND", f"{row['kind']} / {row['category']}"),
            ("GROUP", row["group"]),
            ("STATUS", row["status"]),
            ("SIDE", f"{row['orientation']} at the bottom"),
            ("REFERENCE", str(row["box"])),
            ("SHA-256", row["sha256"][:20]),
        ]
        if d:
            lines.append(("DETECTED", str(d["box"]) if d["box"] else "no"))
            lines.append(("SCORE", f"{d['score']:.3f}"))
        if d.get("box"):
            lines.append(("BOARD IOU", f"{d['box_iou']:.4f}"))
            lines.append(("MAX CORNER", f"{d['max_corner_error']:.1f} px"))
        lines += [
            ("TRUTH" if not i else "", letters[i * n : (i + 1) * n]) for i in range(n)
        ]
        for i, (title, value) in enumerate(lines):
            label(card, title, DETAIL, TOP + 14 + 22 * i, 0.4, MUTED)
            label(card, value, DETAIL + 104, TOP + 14 + 22 * i, 0.42)

    def _truth(self, row: dict) -> np.ndarray:
        name = "reference" if self.view == "boards" else self.view
        return self.found.one(self.model, name, row["id"])[0]

    def _square(self, card: Image, row: dict, automatic: bool) -> None:
        i = self.square
        tile = self.squares(row["id"], automatic)[i][:, :, ::-1]
        card[TOP : TOP + 130, DETAIL : DETAIL + 130] = cv2.resize(
            tile, (130, 130), interpolation=cv2.INTER_NEAREST
        )
        y, p = self.found.one(self.model, self.name, row["id"])
        truth, p = int(y[i]), p[i]
        order = np.argsort(-p, kind="stable")
        name = (
            chess.square_name(square_at(i, row["orientation"]))
            if row["cells"] == 8
            else f"row {i // 3 + 1}, col {i % 3 + 1}"
        )
        label(card, "SELECTED SQUARE", DETAIL, 168, 0.46, MUTED)
        label(card, name, DETAIL + 146, TOP + 26, 0.7, WHITE, 2)
        good = int(order[0]) == truth
        text = "AMBIGUOUS" if truth < 0 else "CORRECT" if good else "WRONG"
        color = MUTED if truth < 0 else GOOD if good else BAD
        label(card, text, DETAIL + 146, TOP + 60, 0.58, color, 2)
        true = "unknown" if truth < 0 else CLASSES[truth].name
        label(card, "TRUE", DETAIL + 146, TOP + 90, 0.4, MUTED)
        label(card, true, DETAIL + 146, TOP + 112, 0.5)
        label(card, "MODELS ON THIS SQUARE", DETAIL, TOP + 164, 0.42, MUTED)
        for j, m in enumerate(self.found.models):
            q = self.found.one(m, self.name, row["id"])[1][i]
            best = int(q.argmax())
            shade = MINT if best == truth else WHITE
            line = f"{m}   {CLASSES[best].name}   {q[best]:.4f}"
            label(card, line, DETAIL, TOP + 188 + 22 * j, 0.46, shade)
        label(card, "TOP FIVE PROBABILITIES", DETAIL, TOP + 280, 0.42, MUTED)
        for j, c in enumerate(order[:5]):
            y0 = TOP + 306 + 24 * j
            shade = MINT if c == truth else WHITE
            label(card, CLASSES[c].name, DETAIL, y0, 0.42, shade)
            end = (DETAIL + 120 + round(130 * float(p[c])), y0)
            cv2.rectangle(card, (DETAIL + 120, y0 - 10), end, shade, -1)
            label(card, f"{p[c]:.4f}", DETAIL + 270, y0, 0.42)


def inspect(folder: Path) -> None:
    loop(WINDOW, Inspector(folder))
