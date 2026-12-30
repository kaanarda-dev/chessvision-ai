"""Turn engine output into checked, readable lines on copies of the board."""

from dataclasses import dataclass

import chess

from .evaluation import Score, Wdl, from_engine, wdl_from_engine


@dataclass(frozen=True)
class Candidate:
    rank: int
    score: Score
    uci: tuple[str, ...]  # The whole variation, the first is the candidate.
    san: tuple[str, ...]
    numbers: tuple[str, ...]  # "12." or "12..." for every move.
    boards: tuple[str, ...]  # Piece placement after every move.
    depth: int
    seldepth: int
    nodes: int
    nps: int
    time_ms: float
    wdl: Wdl | None = None
    cut: bool = False  # The engine sent an illegal move, the rest was dropped.

    @property
    def move(self) -> str:
        return self.uci[0]

    @property
    def source(self) -> str:
        return self.move[:2]

    @property
    def target(self) -> str:
        return self.move[2:4]

    @property
    def promotion(self) -> str | None:
        return self.move[4:] or None

    def words(self) -> list[str]:
        """["12. Nf3", "Nc6", "13. Bb5"], numbers only where they are needed."""
        return [
            f"{n} {s}" if i == 0 or not n.endswith("...") else s
            for i, (n, s) in enumerate(zip(self.numbers, self.san, strict=True))
        ]


def convert(board: chess.Board, moves) -> tuple[list, list, list, list, bool]:
    """Every move is played on a copy. Stops at the first illegal one."""
    copy = board.copy(stack=False)
    uci, san, numbers, boards = [], [], [], []
    for move in moves:
        if move not in copy.legal_moves:
            return uci, san, numbers, boards, True
        uci.append(move.uci())
        san.append(copy.san(move))
        numbers.append(f"{copy.fullmove_number}{'.' if copy.turn else '...'}")
        copy.push(move)
        boards.append(copy.board_fen())
    return uci, san, numbers, boards, False


def candidate(board: chess.Board, info: dict) -> Candidate | None:
    """None if there is no exact score or no legal first move."""
    if "score" not in info or not info.get("pv"):
        return None
    uci, san, numbers, boards, cut = convert(board, info["pv"])
    if not uci:
        return None
    return Candidate(
        info.get("multipv", 1),
        from_engine(info["score"]),
        tuple(uci),
        tuple(san),
        tuple(numbers),
        tuple(boards),
        info.get("depth", 0),
        info.get("seldepth", 0),
        info.get("nodes", 0),
        info.get("nps", 0),
        1000 * info.get("time", 0.0),
        wdl_from_engine(info.get("wdl")),
        cut,
    )


class Collector:
    """Keeps the newest set of lines that belongs together.

    With several lines the engine reports them one after another. In between,
    the new first line can equal the old second one. Such a mixture is held
    back until the last line of the round has arrived.
    """

    def __init__(self, wanted: int):
        self.wanted = wanted
        self._latest: dict[int, dict] = {}
        self._good: list[dict] = []
        self.totals: dict = {}

    def add(self, info: dict) -> bool:
        """Returns whether a new complete set is ready."""
        for name in ("nodes", "nps", "time", "hashfull"):
            if name in info:
                self.totals[name] = info[name]
        exact = "lowerbound" not in info and "upperbound" not in info
        if not exact or not info.get("pv") or "score" not in info:
            return False
        rank = info.get("multipv", 1)
        self._latest[rank] = info
        return rank == self.wanted and self._take()

    def _take(self) -> bool:
        lines = [self._latest[r] for r in sorted(self._latest)]
        first = [i["pv"][0] for i in lines]
        if len(lines) < self.wanted or len(set(first)) < len(first):
            return False
        self._good = lines
        return True

    def lines(self, board: chess.Board, final=False) -> tuple[Candidate, ...]:
        if final and not self._take() and not self._good:
            self._good = [self._latest[r] for r in sorted(self._latest)][:1]
        found = (candidate(board, i) for i in self._good)
        return tuple(c for c in found if c is not None)
