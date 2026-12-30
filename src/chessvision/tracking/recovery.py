"""Bounded searches for readings that one legal move cannot explain."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import perf_counter

from .board_converter import difference, signature_of
from .fen_manager import Position, hypotheses
from .move_detector import Match, after, describe, detect

MOST = 4  # A single move changes at most four squares, castling does.


@dataclass
class Budget:
    """Search ends when either limit is reached. No partial result is used."""

    candidates: int
    milliseconds: float
    clock: Callable[[], float] = perf_counter

    def __post_init__(self):
        self.used, self.exhausted = 0, False
        self.end = self.clock() + self.milliseconds / 1000

    def spend(self) -> bool:
        self.used += 1
        if self.used > self.candidates or self.clock() > self.end:
            self.exhausted = True
        return not self.exhausted


def two_plies(
    position: Position, placement: str, budget: Budget
) -> list[tuple[Match, Match]]:
    """All pairs of legal moves that lead to the observed placement."""
    target = signature_of(placement)
    if difference(signature_of(position.placement), target).bit_count() > 2 * MOST:
        return []
    out: dict[tuple[str, str], tuple[Match, Match]] = {}
    for board in hypotheses(position):
        for move in board.legal_moves:
            if not budget.spend():
                return []
            if difference(after(board, move), target).bit_count() > MOST:
                continue
            first = describe(board, move, position)
            for second in detect(first.position, placement):
                out[first.move.uci(), second.move.uci()] = first, second
    return list(out.values())


def branches(
    nodes: Iterable[tuple[int, Position]], placement: str, budget: Budget
) -> list[tuple[int, Match]]:
    """One legal move played from an earlier known position."""
    target, out = signature_of(placement), []
    for identifier, position in nodes:
        gap = difference(signature_of(position.placement), target).bit_count()
        if gap > MOST:
            continue
        if not budget.spend():
            return []
        out += [(identifier, match) for match in detect(position, placement)]
    return out
