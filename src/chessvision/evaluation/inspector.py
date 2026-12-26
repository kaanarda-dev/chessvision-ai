"""Local OpenCV viewer for stored predictions. No capture and no inference."""

from functools import lru_cache
from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.processing.image_converter import Image
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

from .analysis import Results
from .board_view import (
    BAD,
    GOOD,
    confidence_board,
    frames,
    original,
    predicted_board,
    square_at,
)
from .generation import DOMAINS, read_rgb, unsheet

WINDOW = "ChessVision Generalization Inspector"
SIZE = 448
LEFT, MIDDLE, TOP = 24, 496, 178
DETAIL = 968
FILTERS = ("all", "incorrect", "correct", "high-confidence errors")
TITLES = dict(
    D1="Known style / known theme",
    D2="Unseen style / known theme",
    D3="Known style / unseen theme",
    D4="Unseen style / unseen theme",
)


class Inspector:
    def __init__(self, folder: Path):
        self.found = Results(folder)
        self.model = self.found.models[-1]
        self.domain = "D4"
        self.style = self.theme = None
        self.filter = 0
        self.overlay = True
        self.confidence = False
        self.index = 0
        self.square = 0
        self.original = lru_cache(maxsize=64)(self._original)
        self.refresh()

    def _original(self, domain: str, index: int) -> Image:
        return original(self.found.dataset, self.found.boards[domain][index], SIZE)

    def refresh(self) -> None:
        """Keep boards that contain at least one square of the current filter."""
        d, m = self.domain, self.model
        labels = self.found.labels[d]
        top = self.found.probabilities[m, d].max(-1)
        wrong = self.found.predicted(m, d) != labels
        occupied = labels > 0
        self.marked = (
            occupied | wrong,
            wrong,
            occupied & ~wrong,
            wrong & (top >= 0.9),
        )[self.filter]
        keep = self.marked.any(1)
        for field in ("style", "theme"):
            value = getattr(self, field)
            if value:
                keep = keep & (self.found.recipe_values(d, field) == value)
        self.matches = np.flatnonzero(keep).tolist()
        self.index = min(self.index, max(len(self.matches) - 1, 0))
        self.first_square()

    def first_square(self) -> None:
        if self.matches:
            self.square = int(np.flatnonzero(self.marked[self.matches[self.index]])[0])

    def _cycle(self, field: str) -> None:
        values = [
            None,
            *sorted(set(self.found.recipe_values(self.domain, field).tolist())),
        ]
        setattr(
            self,
            field,
            values[(values.index(getattr(self, field)) + 1) % len(values)],
        )

    def key(self, key: str) -> bool:
        """Return False when the window should close."""
        if key in ("q", "\x1b"):
            return False
        if key in "123" and int(key) <= len(self.found.models):
            self.model = self.found.models[int(key) - 1]
        elif key == "d":
            pair = self.pair
            order = list(DOMAINS)
            self.domain = order[(order.index(self.domain) + 1) % 4]
            self.style = self.theme = None
            self.refresh()
            # Stay on the matched position when the filter still allows it.
            same = [
                i
                for i, b in enumerate(self.matches)
                if self.found.boards[self.domain][b]["pair_id"] == pair
            ]
            self.index = same[0] if same else 0
            self.first_square()
            return True
        elif key in "st":
            self._cycle("style" if key == "s" else "theme")
            self.index = 0
        elif key == "f":
            self.filter = (self.filter + 1) % len(FILTERS)
            self.index = 0
        elif key == "e":
            self.overlay = not self.overlay
            return True
        elif key == "c":
            self.confidence = not self.confidence
            return True
        elif key == "r":
            self.style = self.theme = None
            self.filter = self.index = 0
        elif key in "na" and self.matches:
            step = 1 if key == "n" else -1
            self.index = (self.index + step) % len(self.matches)
            self.first_square()
            return True
        elif key == "x" and self.matches:
            marks = np.flatnonzero(self.marked[self.matches[self.index]])
            later = marks[marks > self.square]
            self.square = int(later[0] if len(later) else marks[0])
            return True
        else:
            return True
        self.refresh()
        return True

    def click(self, x: int, y: int) -> bool:
        """Select a square on either board."""
        for left in (LEFT, MIDDLE):
            if left <= x < left + SIZE and TOP <= y < TOP + SIZE:
                self.square = (y - TOP) * 8 // SIZE * 8 + (x - left) * 8 // SIZE
                return True
        return False

    @property
    def pair(self) -> str | None:
        if not self.matches:
            return None
        return self.found.boards[self.domain][self.matches[self.index]]["pair_id"]

    def draw(self) -> Image:
        card = panel(728, 1330)
        label(card, "ChessVision AI", 24, 40, 0.8, WHITE, 2)
        label(card, "GENERALIZATION INSPECTOR", 250, 38, 0.56, MINT)
        spec = self.found.protocol["models"][self.model]
        m = self.found.metrics[f"{self.model}/{self.domain}"]
        cells = (
            ("1-3 MODEL", f"{self.model} ({spec['augmentation'].upper()})"),
            ("D DOMAIN", f"{self.domain}  {TITLES[self.domain]}"),
            ("S STYLE", self.style or "all"),
            ("T THEME", self.theme or "all"),
            ("F SQUARES", FILTERS[self.filter]),
        )
        x = 24
        for (title, value), width in zip(cells, (170, 366, 150, 160, 250), strict=True):
            cv2.rectangle(card, (x, 58), (x + width, 106), PANEL, -1)
            label(card, title, x + 10, 76, 0.38, MINT)
            label(card, value, x + 10, 97, 0.48)
            x += width + 12
        s, b = m["squares"], m["boards"]
        label(
            card,
            f"Accuracy {100 * s['accuracy']:.2f}%    "
            f"Occupied {100 * s['occupied_accuracy']:.2f}%    "
            f"Macro F1 {s['macro_f1']:.4f}    "
            f"Exact boards {100 * b['exact_accuracy']:.1f}%    "
            f"ECE {m['confidence']['ece']:.4f}    (whole domain, synthetic)",
            24,
            135,
            0.5,
        )
        if self.matches:
            self._board(card)
        else:
            label(card, "No matching boards. Press R to reset.", 380, 380, 0.8, MUTED)
        label(
            card,
            "N / A  Next, previous board     X  Next marked square     Click  Select"
            "     E  Overlay     C  Confidence     R  Reset     Q  Exit",
            24,
            704,
            0.48,
            MUTED,
        )
        return card

    def _board(self, card: Image) -> None:
        i = self.matches[self.index]
        board = self.found.boards[self.domain][i]
        labels = self.found.labels[self.domain][i]
        p = self.found.probabilities[self.model, self.domain][i]
        predicted = p.argmax(-1)
        wrong = predicted != labels
        marks = self.marked[i] if self.overlay else np.zeros(64, bool)
        left = frames(self.original(self.domain, i), marks, wrong, self.square)
        right = (
            confidence_board(p.max(-1), wrong, SIZE)
            if self.confidence
            else predicted_board(predicted, board, SIZE)
        )
        right = frames(right, marks & wrong, wrong, self.square)
        card[TOP : TOP + SIZE, LEFT : LEFT + SIZE] = left
        card[TOP : TOP + SIZE, MIDDLE : MIDDLE + SIZE] = right
        label(card, "ORIGINAL BOARD", LEFT, 168, 0.46, MUTED)
        label(
            card,
            "CONFIDENCE (%)" if self.confidence else "PREDICTED BOARD",
            MIDDLE,
            168,
            0.46,
            MUTED,
        )
        recipe = board["recipe"]
        label(
            card,
            f"{board['pair_id']}   {recipe['style']} / {recipe['theme']}   "
            f"{recipe['resolution']} px   {board['category']}   "
            f"{int(wrong.sum())} errors   board {self.index + 1} of "
            f"{len(self.matches)}",
            LEFT,
            656,
            0.5,
        )
        self._square(card, board, int(labels[self.square]), p[self.square])

    def _square(self, card: Image, board: dict, truth: int, p: np.ndarray) -> None:
        sheet = read_rgb(
            self.found.dataset / f"squares/{self.domain}/{board['pair_id']}.png"
        )
        tile = unsheet(sheet)[self.square][:, :, ::-1]
        card[TOP : TOP + 160, DETAIL : DETAIL + 160] = cv2.resize(
            tile, (160, 160), interpolation=cv2.INTER_NEAREST
        )
        name = chess.square_name(square_at(self.square, board["recipe"]["orientation"]))
        order = np.argsort(-p, kind="stable")
        good = int(order[0]) == truth
        label(card, "SELECTED SQUARE", DETAIL, 168, 0.46, MUTED)
        label(card, name, DETAIL + 180, TOP + 34, 1.0, WHITE, 2)
        label(
            card,
            "CORRECT" if good else "WRONG",
            DETAIL + 180,
            TOP + 72,
            0.6,
            GOOD if good else BAD,
            2,
        )
        entropy = -float(np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0)))
        lines = (
            ("TRUE", CLASSES[truth].name),
            ("PREDICTED", CLASSES[order[0]].name),
            ("MARGIN", f"{p[order[0]] - p[order[1]]:.4f}"),
            ("ENTROPY", f"{entropy:.4f} nat"),
            ("POSITION", board["position_id"]),
        )
        for j, (title, value) in enumerate(lines):
            y = TOP + 194 + 26 * j
            label(card, title, DETAIL, y, 0.42, MUTED)
            label(card, value, DETAIL + 104, y, 0.46)
        label(card, "TOP FIVE PROBABILITIES", DETAIL, TOP + 338, 0.42, MUTED)
        for j, c in enumerate(order[:5]):
            y = TOP + 362 + 21 * j
            color = MINT if c == truth else WHITE
            label(card, CLASSES[c].name, DETAIL, y, 0.42, color)
            cv2.rectangle(
                card,
                (DETAIL + 120, y - 10),
                (DETAIL + 120 + round(130 * float(p[c])), y),
                color,
                -1,
            )
            label(card, f"{p[c]:.4f}", DETAIL + 270, y, 0.42)


def inspect(folder: Path) -> None:
    """Open the viewer on stored results. It never reads the desktop."""
    viewer = Inspector(folder)
    changed = [True]

    def mouse(event, x, y, _flags, _data):
        if event == cv2.EVENT_LBUTTONDOWN and viewer.click(x, y):
            changed[0] = True

    try:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, mouse)
        while True:
            if changed[0]:
                cv2.imshow(WINDOW, viewer.draw())
                changed[0] = False
            code = cv2.waitKey(30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code != -1:
                changed[0] = True
                if not viewer.key(chr(code & 255).lower()):
                    break
    finally:
        cv2.destroyAllWindows()
