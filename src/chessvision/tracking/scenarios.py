"""Short readable stories for the inspector, the lessons and the tests."""

import chess

from .events import Observation

SECOND = 1.0


def boards(moves: str, fen: str = chess.STARTING_FEN) -> list[chess.Board]:
    """Start position and the position after every SAN move."""
    board = chess.Board(fen)
    out = [board.copy(stack=False)]
    for san in moves.split():
        board.push_san(san)
        out.append(board.copy(stack=False))
    return out


def seen(positions) -> list[Observation]:
    """Boards or placements as confirmed readings, one per second."""
    out = []
    for i, item in enumerate(positions):
        place = item if isinstance(item, str) else item.board_fen()
        out.append(Observation(i + 1, i * SECOND, place, 1.0))
    return out


def _pick(moves: str, order, fen: str = chess.STARTING_FEN) -> list[Observation]:
    line = boards(moves, fen)
    return seen([line[i] for i in order])


def scenarios() -> dict[str, tuple[str, list[Observation]]]:
    """Name: (start FEN, readings)."""
    start, out = chess.STARTING_FEN, {}
    out["castling"] = (
        start,
        seen(boards("e4 e5 Nf3 Nc6 Bc4 d6 O-O Bg4 d3 Qd7 c3 O-O-O")),
    )
    out["en passant"] = start, seen(boards("e4 a6 e5 d5 exd6 cxd6"))
    fen = "1n4k1/P7/8/8/8/8/6p1/K6R w - - 0 1"
    out["promotion"] = fen, seen(boards("axb8=N gxh1=Q+", fen))
    line = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6"
    out["one step back and forward"] = start, _pick(line, [0, 1, 2, 3, 2, 1, 2, 3, 4])
    out["fast browsing"] = start, _pick(line, [*range(9), 2, 7, 0, 5, 8])
    out["one missed position"] = start, _pick(line, [0, 1, 2, 4, 5, 7, 8])
    out["too many missed positions"] = start, _pick(line, [0, 1, 6, 1, 2])
    first, second = boards("e4 e5 Nf3 Nc6"), boards("e4 e5 Bc4")
    out["new branch"] = start, seen([*first, first[2], second[3]])
    fen = "1r5k/P7/8/8/8/8/8/K7 w - - 0 1"
    out["several explanations"] = (
        fen,
        seen([chess.Board(fen), "r6k/8/8/8/8/8/8/K7"]),
    )
    wrong = boards("e4 e5 Nf3")
    broken = wrong[2].copy()
    broken.remove_piece_at(chess.H2)
    out["wrong reading"] = start, seen([*wrong[:3], broken, *wrong[2:]])
    kingless = wrong[2].copy()
    kingless.remove_piece_at(chess.E8)
    out["missing king"] = start, seen([*wrong[:3], kingless, wrong[3]])
    out["checkmate"] = start, seen(boards("f3 e5 g4 Qh4#"))
    return out
