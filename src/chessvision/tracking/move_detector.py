"""One observed placement against all legal moves of one position."""

from dataclasses import dataclass, field

import chess

from .board_converter import Signature, difference, names, signature, signature_of
from .events import Candidate
from .fen_manager import Position, advance, hypotheses


@dataclass(frozen=True)
class Match:
    move: chess.Move
    san: str
    side: bool
    piece: str
    captured: str | None
    position: Position


@dataclass
class Trace:
    """Counts and reasons of a search."""

    changed: int = 0
    candidates: list[Candidate] = field(default_factory=list)
    tried: int = 0


def describe(board: chess.Board, move: chess.Move, position: Position) -> Match:
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not board.turn)
    if board.is_castling(move):
        captured = None
    return Match(
        move,
        board.san(move),
        board.turn,
        board.piece_at(move.from_square).symbol(),
        captured.symbol() if captured else None,
        advance(position, board, move),
    )


def after(board: chess.Board, move: chess.Move) -> Signature:
    copy = board.copy(stack=False)
    copy.push(move)
    return signature(copy)


def detect(position: Position, placement: str, trace: Trace | None = None):
    """Legal moves whose result is exactly the observed placement.

    The changed squares only save work: a piece that moved left one changed
    square and arrived on another. The decision is the complete comparison.
    """
    target = signature_of(placement)
    changed = difference(signature_of(position.placement), target)
    found: dict[str, Match] = {}
    seen: set[str] = set()
    for board in hypotheses(position):
        moves = board.legal_moves if trace is not None else None
        if moves is None:
            moves = board.generate_legal_moves(changed, changed)
        for move in moves:
            uci = move.uci()
            if uci in seen:
                continue
            seen.add(uci)
            a, b = move.from_square, move.to_square
            if not changed >> a & 1 or not changed >> b & 1:
                # Without a trace only en passant gets here, its masks are loose.
                if trace is not None:
                    still = chess.square_name(a if not changed >> a & 1 else b)
                    trace.candidates.append(Candidate(uci, f"{still} did not change"))
                continue
            left = difference(after(board, move), target)
            if trace is not None:
                trace.tried += 1
                reason = "" if not left else "differs on " + " ".join(names(left))
                trace.candidates.append(Candidate(uci, reason))
            if not left:
                found[uci] = describe(board, move, position)
    if trace is not None:
        trace.changed = changed
        trace.candidates.sort(key=lambda c: (bool(c.reason), "did not" in c.reason))
    return list(found.values())
