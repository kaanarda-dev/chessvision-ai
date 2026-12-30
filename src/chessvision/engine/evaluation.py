"""Scores from White's side. Centipawns, mates and finished games stay apart."""

from dataclasses import dataclass
from math import tanh

import chess
import chess.engine

SCALE = 400  # Centipawns at which the bar has covered 76 percent of its way.
ROOM = 0.46  # Only a mate or a finished game fills the bar completely.


@dataclass(frozen=True)
class Score:
    """kind is cp, mate or end. A positive value is good for White.

    For "mate" the value is the number of moves, for "end" 1, 0 or -1.
    """

    kind: str
    value: int

    def flipped(self) -> "Score":
        return Score(self.kind, -self.value)

    def seen_by(self, side: bool) -> "Score":
        return self if side == chess.WHITE else self.flipped()

    @property
    def pawns(self) -> float | None:
        return self.value / 100 if self.kind == "cp" else None

    @property
    def share(self) -> float:
        """White's part of the bar, 0 to 1. A picture, not a probability."""
        if self.kind == "cp":
            return 0.5 + ROOM * tanh(self.value / SCALE)
        return 0.5 + 0.5 * ((self.value > 0) - (self.value < 0))

    def text(self) -> str:
        if self.kind == "cp":
            return f"{self.value / 100:+.2f}" if self.value else "0.00"
        if self.kind == "mate":
            return f"{'+' if self.value > 0 else '-'}M{abs(self.value)}"
        return {1: "1-0", 0: "1/2-1/2", -1: "0-1"}[self.value]

    def meaning(self) -> str:
        side = "White" if self.value > 0 else "Black"
        if self.kind == "mate":
            return f"{side} has a forced mate in {abs(self.value)}"
        if self.kind == "end":
            return f"{side} won" if self.value else "Draw"
        size = abs(self.value)
        if size < 30:
            return "About equal"
        word = "slightly better" if size < 100 else "better"
        return f"{side} is {word if size < 300 else 'clearly better'}"


def from_engine(score: chess.engine.PovScore) -> Score:
    """python-chess stores the side the number belongs to, so .white() is safe."""
    white = score.white()
    if white.is_mate():
        moves = white.mate()
        if moves:
            return Score("mate", moves)
        return Score("end", 1 if white > chess.engine.Cp(0) else -1)
    return Score("cp", white.score())


@dataclass(frozen=True)
class Wdl:
    """Win, draw and loss per thousand for White, by Stockfish's own model.

    The model was fitted to Stockfish playing itself at a long time control.
    It does not describe games between people.
    """

    win: int
    draw: int
    loss: int

    def text(self) -> str:
        return "/".join(f"{v / 10:.0f}" for v in (self.win, self.draw, self.loss))


def wdl_from_engine(found: chess.engine.PovWdl | None) -> Wdl | None:
    return None if found is None else Wdl(*found.white())
