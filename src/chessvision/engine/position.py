"""Positions an engine may see: complete, legal and with their known past."""

from dataclasses import dataclass
from functools import lru_cache

import chess

from chessvision.tracking.fen_manager import FenError, parse, text_of
from chessvision.tracking.pgn_exporter import games
from chessvision.tracking.tracker import Snapshot, Sync, Tracking


class NoPosition(ValueError):
    """There is nothing that may be analyzed now. The text says why."""


BLOCKED = {
    Tracking.UNINITIALIZED: "There is no game yet.",
    Tracking.WAITING_FOR_BOARD: "No board is visible yet.",
    Tracking.POSITION_RECOGNIZED: "Press W to start a game from the seen board.",
    Tracking.WAITING_FOR_STABILITY: "The board is not stable.",
    Tracking.BOARD_LOST: "The board is not visible.",
    Tracking.RECOVERING: "The seen board is not explained yet.",
    Tracking.DESYNCHRONIZED: "The game does not fit the seen board.",
    Tracking.AMBIGUOUS: "Several moves are possible. Choose one on page 2.",
}


@lru_cache(maxsize=1024)
def _replay(start: str, moves: tuple[str, ...]) -> tuple[chess.Board, tuple]:
    board, past = chess.Board(start), []
    for uci in moves:
        past.append(" ".join(text_of(board).split()[:4]))
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {uci}")
        board.push(move)
    # Positions before the last capture or pawn move can never return.
    count = min(board.halfmove_clock, len(past))
    return board, (text_of(board), tuple(past[len(past) - count :]))


@dataclass(frozen=True)
class AnalysisPosition:
    start: str
    moves: tuple[str, ...] = ()
    label: str = ""  # For the user only.

    def board(self) -> chess.Board:
        """A private copy with its move stack, so that repetitions are known."""
        return _replay(self.start, self.moves)[0].copy()

    @property
    def fen(self) -> str:
        return self.key[0]

    @property
    def key(self) -> tuple:
        """Equal only for the same FEN and the same relevant past."""
        return _replay(self.start, self.moves)[1]

    @property
    def past_known(self) -> bool:
        """False if earlier positions that could be repeated were not given."""
        return _replay(self.start, self.moves)[0].halfmove_clock <= len(self.moves)


@dataclass(frozen=True)
class Ending:
    """The game is over by itself. No engine is asked."""

    text: str
    winner: int  # 1 white, 0 draw, -1 black.


def ending(board: chess.Board) -> Ending | None:
    if board.is_checkmate():
        winner = -1 if board.turn else 1
        return Ending(f"Checkmate, {'white' if winner > 0 else 'black'} won", winner)
    for over, text in (
        (board.is_stalemate, "Stalemate"),
        (board.is_insufficient_material, "Draw, insufficient material"),
        (board.is_seventyfive_moves, "Draw, 75 moves without progress"),
        (board.is_fivefold_repetition, "Draw, fivefold repetition"),
    ):
        if over():
            return Ending(text, 0)
    return None


def claims(board: chess.Board) -> tuple[str, ...]:
    """Draws that a player may claim. The game goes on if nobody does."""
    out = []
    if board.is_repetition(3):
        out.append("threefold repetition")
    if board.halfmove_clock >= 100:
        out.append("50 moves without progress")
    if not out and board.can_claim_draw():
        out.append("a draw with a suitable next move")
    return tuple(out)


def from_fen(text: str, label="FEN") -> AnalysisPosition:
    position = parse(text)
    if not position.complete:
        missing = ", ".join(sorted(position.unknown))
        raise FenError(f"The engine needs a complete FEN. Missing: {missing}")
    return AnalysisPosition(position.full_fen, (), label)


def from_pgn(text: str) -> tuple[AnalysisPosition, int]:
    """End of the main line of the first game, and the number of games."""
    found = games(text)
    game = found[0]
    start = from_fen(game.board().fen()).start
    moves = tuple(m.uci() for m in game.mainline_moves())
    return AnalysisPosition(start, moves, "PGN"), len(found)


def from_game(snap: Snapshot, review: int | None = None) -> AnalysisPosition:
    """The tracked position, or an earlier one that the user looks at.

    Only validated positions of the game are used, never a reading. While the
    picture and the game do not agree, the followed position is refused.
    """
    if snap.node is None:
        raise NoPosition(BLOCKED[Tracking.UNINITIALIZED])
    if review is None:
        if snap.state in BLOCKED:
            raise NoPosition(BLOCKED[snap.state])
        if snap.sync is not Sync.SYNCED:
            raise NoPosition(BLOCKED[Tracking.DESYNCHRONIZED])
        ids = [r.node for r in snap.rows]
        index = ids.index(snap.node.id) + 1 if snap.node.id in ids else 0
    else:
        index = review + 1
    fens = [snap.start, *(r.fen for r in snap.rows)]
    if index >= len(fens) or fens[index] is None:
        raise NoPosition("The FEN is not complete. Set the missing fields on page 2.")
    first = index
    while first and fens[first - 1]:
        first -= 1
    row = snap.rows[index - 1] if index else None
    label = f"{row.label} {row.san}" if row else "start"
    moves = tuple(r.uci for r in snap.rows[first:index])
    return AnalysisPosition(fens[first], moves, label)
