"""Specialist Evaluation Inspector. Stored predictions only, no model runs."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.evaluation.board_view import BAD, GOOD, confidence_board, frames
from chessvision.evaluation.real.importer import read_image
from chessvision.evaluation.real.views import drawn, letter
from chessvision.evaluation.real.window import loop
from chessvision.ml.specialist.campaign import FOLDER, cached
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

from .coverage import coordinates

WINDOW = "ChessVision AI - Specialist Evaluation"
SIZE = 448
LEFT, MIDDLE, TOP, DETAIL = 24, 496, 178, 968
VIEWS = ("prediction", "truth", "confidence")


class Inspector:
    def __init__(self, run: Path):
        self.run, self.result = run, cached(run)
        self.methods = list(self.result["methods"])
        self.boards = self.result["boards"]
        with np.load(run / FOLDER / "predictions.npz") as data:
            self.data = {k: data[k] for k in data.files}
        self.labels = self.data["labels"]
        self.method = self.methods.index(self.result["primary"])
        self.board = self.square = self.view = 0
        self.incorrect = self.automatic = False
        self.picture = lru_cache(maxsize=None)(self._picture)

    @property
    def name(self) -> str:
        return self.methods[self.method]

    def found(self, name: str) -> np.ndarray:
        kind = "automatic" if self.automatic else "ids"
        return self.data[f"{name}_{kind}"][self.board]

    def wrong(self, name: str) -> np.ndarray:
        return self.found(name) != self.labels[self.board]

    def _picture(self, board: int) -> np.ndarray:
        path = self.run / FOLDER / "boards" / f"{self.boards[board]['id']}.png"
        return cv2.resize(read_image(path), (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    def key(self, key: str) -> bool:
        """Return False when the window should close."""
        if key in ("q", "\x1b"):
            return False
        if key in "an":
            step = 1 if key == "n" else -1
            self.board = (self.board + step) % len(self.boards)
        elif key in "123456789" and int(key) <= len(self.methods):
            self.method = int(key) - 1
        elif key == "m":
            self.method = (self.method + 1) % len(self.methods)
        elif key == "v":
            self.view = (self.view + 1) % len(VIEWS)
        elif key == "f":
            self.incorrect = not self.incorrect
        elif key == "b":
            self.automatic = not self.automatic
        elif key == "x":
            marks = np.flatnonzero(self.wrong(self.name))
            if len(marks):
                later = marks[marks > self.square]
                self.square = int(later[0] if len(later) else marks[0])
        return True

    def click(self, x: int, y: int) -> bool:
        for left in (LEFT, MIDDLE):
            if left <= x < left + SIZE and TOP <= y < TOP + SIZE:
                self.square = (y - TOP) * 8 // SIZE * 8 + (x - left) * 8 // SIZE
                return True
        return False

    def draw(self) -> np.ndarray:
        card, name, row = panel(760, 1330), self.name, self.boards[self.board]
        m = self.result["methods"][name]
        label(card, "ChessVision AI", 24, 40, 0.8, WHITE, 2)
        label(card, "SPECIALIST EVALUATION", 250, 38, 0.56, MINT)
        tag = "   PRIMARY" if name == self.result["primary"] else ""
        cells = (
            ("1-9, M METHOD", name + tag, 330),
            ("V VIEW", VIEWS[self.view], 170),
            (
                "B BOUNDARY",
                "automatic detector" if self.automatic else "verified",
                210,
            ),
            ("F FRAMES", "errors only" if self.incorrect else "pieces, errors", 190),
        )
        x = 24
        for title, value, width in cells:
            cv2.rectangle(card, (x, 58), (x + width, 106), PANEL, -1)
            label(card, title, x + 10, 76, 0.38, MINT)
            label(card, value, x + 10, 97, 0.48)
            x += width + 12
        label(card, self._headline(m), 24, 135, 0.5)
        missed = self.automatic and not self.data["detected"][self.board]
        y, found, wrong = self.labels[self.board], self.found(name), self.wrong(name)
        marks = wrong if self.incorrect else (y > 0) | wrong
        left = frames(self.picture(self.board), marks, wrong, self.square)
        view = VIEWS[self.view]
        if missed and view != "truth":
            right = panel(SIZE, SIZE)
            label(right, "BOARD NOT DETECTED", 90, 220, 0.75, BAD, 2)
        elif view == "confidence":
            right = self._confidence(name, wrong)
        else:
            right = drawn(y if view == "truth" else found, row, SIZE)
        if view != "confidence" and not (missed and view != "truth"):
            right = frames(right, marks & wrong, wrong, self.square)
        card[TOP : TOP + SIZE, LEFT : LEFT + SIZE] = left
        card[TOP : TOP + SIZE, MIDDLE : MIDDLE + SIZE] = right
        label(card, "BOARD", LEFT, 168, 0.46, MUTED)
        label(card, view.upper(), MIDDLE, 168, 0.46, MUTED)
        count = int(wrong.sum())
        label(
            card,
            f"{row['id']}   {row['category']}   {row['orientation']} at the bottom   "
            f"{64 - count} / 64 correct   board {self.board + 1} of {len(self.boards)}",
            LEFT,
            656,
            0.5,
        )
        text = "COMPLETE BOARD CORRECT" if not count else f"{count} WRONG SQUARES"
        label(card, text, LEFT, 686, 0.56, BAD if count else GOOD, 2)
        self._square(card)
        label(
            card,
            "N/A Next, previous   1-9, M Method   V View   B Boundary   "
            "F Errors only   X Next error   Click Select   Q Exit",
            24,
            738,
            0.44,
            MUTED,
        )
        return card

    def _headline(self, m: dict) -> str:
        if self.automatic:
            a = m["automatic"]
            return (
                f"All boards: detected {a['detected']}/{a['boards']}    "
                f"Squares {100 * a['square_accuracy']:.2f}%    "
                f"Exact boards {a['exact']}/{a['boards']}"
            )
        s, b = m["squares"], m["boards"]
        return (
            f"All boards: squares {100 * s['accuracy']:.2f}%    "
            f"Occupied {100 * s['occupied_accuracy']:.2f}%    "
            f"Empty {100 * s['empty_accuracy']:.2f}%    "
            f"Exact boards {b['exact']}/{b['boards']}    "
            f"King errors {m['king_errors']}/{m['kings']}"
        )

    def _confidence(self, name: str, wrong) -> np.ndarray:
        """Probabilities exist for networks on the verified boundary only."""
        p = self.data.get(f"{name}_probabilities")
        if p is None or self.automatic:
            out = panel(SIZE, SIZE)
            text = "Not stored" if p is not None else "Template cost, no probability"
            label(out, text, 60, 220, 0.6, MUTED)
            return out
        return confidence_board(p[self.board].max(-1), wrong, SIZE)

    def _square(self, card: np.ndarray) -> None:
        b, i = self.board, self.square
        tile = self.data["squares"][b, i][:, :, ::-1]
        card[TOP : TOP + 130, DETAIL : DETAIL + 130] = cv2.resize(
            tile, (130, 130), interpolation=cv2.INTER_NEAREST
        )
        truth, found = int(self.labels[b, i]), int(self.found(self.name)[i])
        good = truth == found
        place = coordinates(self.boards[b]["orientation"])[i]
        label(card, "SELECTED SQUARE", DETAIL, 168, 0.46, MUTED)
        label(card, place, DETAIL + 146, TOP + 26, 0.7, WHITE, 2)
        text, color = ("CORRECT", GOOD) if good else ("WRONG", BAD)
        label(card, text, DETAIL + 146, TOP + 60, 0.58, color, 2)
        label(card, "TRUE", DETAIL + 146, TOP + 90, 0.4, MUTED)
        label(card, CLASSES[truth].name, DETAIL + 146, TOP + 112, 0.5)
        label(card, "ALL METHODS ON THIS SQUARE", DETAIL, TOP + 160, 0.42, MUTED)
        for n, name in enumerate(self.methods):
            value = int(self.found(name)[i])
            shade = MINT if value == truth else BAD
            y = TOP + 182 + 19 * n
            label(card, f"{n + 1} {name}", DETAIL, y, 0.4, WHITE)
            text = "no board" if value < 0 else CLASSES[value].name
            label(card, text, DETAIL + 180, y, 0.4, shade)
        top = TOP + 200 + 19 * len(self.methods)
        p = self.data.get(f"{self.name}_probabilities")
        if self.automatic:
            return
        if p is None:
            cost = self.data[f"{self.name}_cost"][b, i]
            margin = self.data[f"{self.name}_margin"][b, i]
            label(card, "TEMPLATE COST (lower is better)", DETAIL, top, 0.42, MUTED)
            text = f"{cost:.5f}   next class +{margin:.5f}"
            label(card, text, DETAIL, top + 22, 0.46)
            return
        label(card, "TOP PROBABILITIES", DETAIL, top, 0.42, MUTED)
        for n, c in enumerate(np.argsort(-p[b, i], kind="stable")[:3]):
            y, value = top + 22 + 20 * n, float(p[b, i, c])
            shade = MINT if c == truth else WHITE
            label(card, f"{letter(c)} {CLASSES[c].name}", DETAIL, y, 0.42, shade)
            end = (DETAIL + 140 + round(110 * value), y)
            cv2.rectangle(card, (DETAIL + 140, y - 10), end, shade, -1)
            label(card, f"{value:.4f}", DETAIL + 270, y, 0.42)


def inspect(run: Path) -> None:
    loop(WINDOW, Inspector(run))
