"""Translate 64 class numbers in visual order to a piece placement and back.

Visual order starts at the top left of the picture. The placement does not
depend on the side at the bottom, so turning the board is never a move.
"""

from functools import lru_cache

import chess
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.evaluation.board_view import square_at

type Signature = tuple[int, ...]


def to_board(ids, orientation: str) -> chess.BaseBoard:
    ids = np.asarray(ids)
    if ids.shape != (64,) or ids.min() < 0 or ids.max() > 12:
        raise ValueError("Expected 64 class numbers from 0 to 12")
    if orientation not in ("white", "black"):
        raise ValueError("Orientation must be white or black")
    board = chess.BaseBoard(None)
    for index in np.flatnonzero(ids):
        piece = chess.Piece.from_symbol(CLASSES[int(ids[index])].symbol)
        board.set_piece_at(square_at(int(index), orientation), piece)
    return board


def to_placement(ids, orientation: str) -> str:
    """First field of a FEN. Nothing else can be read from one picture."""
    return to_board(ids, orientation).board_fen()


@lru_cache(maxsize=512)
def to_ids(placement: str, orientation: str) -> tuple[int, ...]:
    """Class numbers in visual order, for drawing."""
    board = chess.BaseBoard(placement)
    numbers = {c.symbol: c.id for c in CLASSES}
    out = []
    for index in range(64):
        piece = board.piece_at(square_at(index, orientation))
        out.append(numbers[piece.symbol()] if piece else 0)
    return tuple(out)


def signature(board: chess.BaseBoard) -> Signature:
    """Bitboards that identify a placement. Faster to compare than text."""
    return (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[chess.WHITE],
        board.occupied_co[chess.BLACK],
    )


@lru_cache(maxsize=4096)
def signature_of(placement: str) -> Signature:
    return signature(chess.BaseBoard(placement))


def difference(a: Signature, b: Signature) -> int:
    """Bitboard of squares that do not hold the same piece."""
    out = 0
    for x, y in zip(a, b, strict=True):
        out |= x ^ y
    return out


def visible_squares(flags, orientation: str) -> int:
    """Bitboard of 64 flags in visual order."""
    out = 0
    for index in np.flatnonzero(flags):
        out |= 1 << square_at(int(index), orientation)
    return out


def names(squares: int) -> tuple[str, ...]:
    return tuple(chess.square_name(s) for s in chess.scan_forward(squares))


def turned(placement: str) -> str:
    """The same picture read with the other side at the bottom."""
    board = chess.BaseBoard(placement)
    board.apply_transform(chess.flip_vertical)
    board.apply_transform(chess.flip_horizontal)
    return board.board_fen()
