"""Positions with explicit gaps. A picture shows only the first FEN field.

Position.fen is always a complete working FEN for python-chess. The names in
Position.unknown say which of its fields are assumptions. full_fen is None
until nothing is assumed any more.
"""

from dataclasses import dataclass, replace

import chess

FIELDS = ("turn", "castling", "en_passant", "halfmove", "fullmove")
ALL_UNKNOWN = frozenset(FIELDS)
MESSAGES = {
    chess.STATUS_NO_WHITE_KING: "no white king",
    chess.STATUS_NO_BLACK_KING: "no black king",
    chess.STATUS_TOO_MANY_KINGS: "too many kings",
    chess.STATUS_TOO_MANY_WHITE_PAWNS: "more than 8 white pawns",
    chess.STATUS_TOO_MANY_BLACK_PAWNS: "more than 8 black pawns",
    chess.STATUS_PAWNS_ON_BACKRANK: "a pawn on the first or last rank",
    chess.STATUS_TOO_MANY_WHITE_PIECES: "more than 16 white pieces",
    chess.STATUS_TOO_MANY_BLACK_PIECES: "more than 16 black pieces",
    chess.STATUS_BAD_CASTLING_RIGHTS: "castling rights without king and rook at home",
    chess.STATUS_INVALID_EP_SQUARE: "impossible en passant square",
    chess.STATUS_OPPOSITE_CHECK: "the side that just moved is in check",
    chess.STATUS_EMPTY: "empty board",
    chess.STATUS_TOO_MANY_CHECKERS: "too many checking pieces",
    chess.STATUS_IMPOSSIBLE_CHECK: "impossible check",
}
# Problems that a different side to move or castling field cannot repair.
TURN_ONLY = (
    chess.STATUS_OPPOSITE_CHECK
    | chess.STATUS_TOO_MANY_CHECKERS
    | chess.STATUS_IMPOSSIBLE_CHECK
)


class FenError(ValueError):
    """The text or placement cannot be a chess position."""


def problems(board: chess.Board) -> list[str]:
    status = board.status()
    return [text for flag, text in MESSAGES.items() if status & flag]


def text_of(board: chess.Board) -> str:
    """Project convention: the en passant square appears only if a legal
    capture exists. Two equal situations then have equal text."""
    return board.fen(en_passant="legal")


@dataclass(frozen=True)
class Position:
    fen: str
    unknown: frozenset[str] = frozenset()
    assumed: str = ""  # Castling letters that are possible but not proven.

    @property
    def placement(self) -> str:
        return self.fen.split()[0]

    @property
    def complete(self) -> bool:
        return not self.unknown

    @property
    def full_fen(self) -> str | None:
        """None while any field is an assumption."""
        return self.fen if self.complete else None

    def field(self, name: str) -> str | None:
        """One FEN field as text, None if unknown."""
        if name in self.unknown:
            return None
        return self.fen.split()[1 + FIELDS.index(name)]

    def describe(self) -> str:
        """FEN with a question mark for every unknown field."""
        return " ".join([self.placement, *(self.field(f) or "?" for f in FIELDS)])

    def board(self) -> chess.Board:
        return chess.Board(self.fen)


STANDARD = Position(chess.STARTING_FEN)


def _possible_castling(board: chess.Board) -> str:
    """All rights that kings and rooks on their home squares would allow."""
    copy = board.copy(stack=False)
    copy.castling_rights = chess.BB_CORNERS & copy.rooks
    copy.castling_rights = copy.clean_castling_rights()
    return "" if (text := copy.castling_xfen()) == "-" else text


def possible_en_passant(board: chess.Board) -> list[int]:
    """Targets that would allow a legal capture for the side to move."""
    out = []
    rank = 5 if board.turn == chess.WHITE else 2
    behind = 8 if board.turn == chess.WHITE else -8
    for target in range(8 * rank, 8 * rank + 8):
        pawn = board.piece_at(target - behind)
        if (
            pawn == chess.Piece(chess.PAWN, not board.turn)
            and not board.piece_at(target)
            and not board.piece_at(target + behind)
        ):
            copy = board.copy(stack=False)
            copy.ep_square = target
            if copy.has_legal_en_passant():
                out.append(target)
    return out


def from_placement(placement: str) -> Position:
    """A recognized board without any history. Raises FenError if impossible."""
    try:
        board = chess.Board(f"{placement} w - - 0 1")
    except ValueError as exc:
        raise FenError(f"Not a piece placement: {exc}") from exc
    basic = [
        text
        for flag, text in MESSAGES.items()
        if board.status() & flag and not flag & TURN_ONLY
    ]
    if basic:
        raise FenError(", ".join(basic))
    valid = []
    for color in (chess.WHITE, chess.BLACK):
        board.turn = color
        if board.is_valid():
            valid.append(color)
    if not valid:
        raise FenError("check is impossible for both sides to move")
    board.turn = valid[0]
    letters = _possible_castling(board)
    board.set_castling_fen(letters or "-")
    unknown = set(ALL_UNKNOWN)
    if len(valid) == 1:
        unknown.discard("turn")  # Only one side can be in check now.
    if not letters:
        unknown.discard("castling")
    options = []
    for color in valid:
        copy = board.copy(stack=False)
        copy.turn = color
        options += possible_en_passant(copy)
    if not options:
        unknown.discard("en_passant")
    return Position(text_of(board), frozenset(unknown), letters)


def parse(text: str) -> Position:
    """Complete FEN, a placement alone, or a FEN with ? for unknown fields."""
    parts = text.split()
    if len(parts) == 1:
        return from_placement(parts[0])
    if len(parts) != 6:
        raise FenError("A FEN has 6 fields, or give only the piece placement")
    base = None
    if "?" in parts[1:]:
        base = from_placement(parts[0])
        guess = base.fen.split()
        filled = [g if p == "?" else p for p, g in zip(parts, guess, strict=True)]
    else:
        filled = parts
    if any(not n.isascii() or not n.isdigit() for n in filled[4:]) or filled[5] == "0":
        raise FenError("The move counters must be whole numbers, the last from 1")
    try:
        board = chess.Board(" ".join(filled))
    except ValueError as exc:
        raise FenError(f"Invalid FEN: {exc}") from exc
    if found := problems(board):
        raise FenError("Impossible position: " + ", ".join(found))
    unknown = frozenset(
        f
        for f, p in zip(FIELDS, parts[1:], strict=True)
        if p == "?" and f in base.unknown
    )
    return Position(
        text_of(board), unknown, base.assumed if "castling" in unknown else ""
    )


def supply(position: Position, **values: str) -> Position:
    """Fill unknown fields with values given by the user."""
    if set(values) - set(FIELDS):
        raise FenError("Unknown field")
    parts = position.describe().split()
    for name, value in values.items():
        parts[1 + FIELDS.index(name)] = value
    if "turn" in values and "en_passant" not in values:
        # The old target belongs to the other side.
        parts[3] = parts[3] if parts[3] == "?" else "-"
    return parse(" ".join(parts))


def hypotheses(position: Position) -> list[chess.Board]:
    """Boards that agree with everything known. One if nothing is missing."""
    board = position.board()
    turns = [board.turn]
    if "turn" in position.unknown:
        turns = []
        for color in (chess.WHITE, chess.BLACK):
            board.turn = color
            if not board.status() & TURN_ONLY:
                turns.append(color)
    out = []
    for color in turns:
        base = board.copy(stack=False)
        base.turn = color
        if color != position.board().turn:
            base.ep_square = None
        out.append(base)
        if "en_passant" in position.unknown:
            for target in possible_en_passant(base):
                copy = base.copy(stack=False)
                copy.ep_square = target
                out.append(copy)
    return out


def advance(position: Position, board: chess.Board, move: chess.Move) -> Position:
    """Position after a legal move. board is the matching hypothesis."""
    zeroing = board.is_zeroing(move)
    after = board.copy(stack=False)
    after.push(move)
    unknown = set(position.unknown) - {"turn", "en_passant"}
    left = after.castling_xfen()
    assumed = "".join(c for c in position.assumed if c in left)
    if not assumed:
        unknown.discard("castling")
    if zeroing:
        unknown.discard("halfmove")
    return replace(
        position, fen=text_of(after), unknown=frozenset(unknown), assumed=assumed
    )
