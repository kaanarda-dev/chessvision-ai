"""One reproducible endpoint per game, with replayable legal move history."""

from hashlib import sha256
from random import Random

import chess

OPENINGS = (
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O",
    "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6",
    "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",
    "e4 e6 d4 d5 Nc3 Bb4",
    "Nf3 d5 g3 c5 Bg2 Nc6 O-O",
    "e4 c6 d4 d5 e5 Bf5",
)
PROMOTION = "a4 h5 a5 h4 a6 h3 axb7 hxg2 bxa8=Q gxh1=Q"


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()[:24]


def checked(fen: str) -> chess.Board:
    board = chess.Board(fen)
    if len(fen.split()) != 6 or not board.is_valid():
        raise ValueError("Invalid FEN position")
    return board


def describe(board: chess.Board, seed: int) -> dict:
    moves = [m.uci() for m in board.move_stack]
    count = len(board.piece_map())
    phase = (
        "start"
        if not moves
        else "sparse"
        if count <= 8
        else "endgame"
        if count <= 15
        else "opening"
        if len(moves) <= 20
        else "middlegame"
    )
    return dict(
        game_id=digest(" ".join(moves)),
        position_id=digest(board.board_fen()),
        fen=board.fen(),
        moves=moves,
        move_number=board.fullmove_number,
        seed=seed,
        piece_count=count,
        category=phase,
        crowded=count >= 28,
        promotion=any(len(m) == 5 for m in moves),
        castling=any(m in ("e1g1", "e1c1", "e8g8", "e8c8") for m in moves),
    )


def generate(index: int, seed: int, strategy: str = "mixed") -> dict:
    """Mix opening families and material targets with weighted legal continuations."""
    game_seed = (seed << 32) + index
    rng = Random(game_seed)
    board = chess.Board()
    if index == 0:
        return describe(board, game_seed)
    line = PROMOTION if index == 1 else rng.choice(OPENINGS)
    for token in line.split():
        board.push_san(token)
    mode = index % 12
    target = rng.randint(5, 8) if mode == 2 else rng.randint(10, 15) if mode == 3 else 0
    if strategy == "opening":
        target = 0
    plies = (
        180
        if target
        else rng.randint(3, 10)
        if strategy == "opening" or mode < 7
        else rng.randint(14, 47)
    )
    for _ in range(plies):
        moves = list(board.legal_moves)
        if (
            not moves
            or board.is_fivefold_repetition()
            or board.is_insufficient_material()
            or board.halfmove_clock >= 100
            or len(board.piece_map()) <= target
        ):
            break
        captures = [m for m in moves if board.is_capture(m)]
        if captures and rng.random() < (
            0.88 if target or strategy == "capture" else 0.23
        ):
            move = rng.choice(captures)
        else:

            def weight(m: chess.Move) -> int:
                return (
                    1
                    + int(bool(chess.BB_SQUARES[m.to_square] & chess.BB_CENTER)) * 3
                    + int(board.is_castling(m)) * 14
                    + int(bool(m.promotion)) * 12
                    + int(board.piece_type_at(m.from_square) == chess.PAWN)
                )

            move = rng.choices(moves, weights=[weight(m) for m in moves])[0]
        board.push(move)
    if not board.is_valid():
        raise ValueError("Move generator produced invalid position")
    return describe(board, game_seed)


def replay(source: dict) -> chess.Board:
    """Verify every move from the starting position and all derived identities."""
    board = chess.Board()
    for uci in source["moves"]:
        if board.is_game_over():
            raise ValueError("Move after game end")
        move = board.parse_uci(uci)
        if not move:
            raise ValueError("Null move is not legal in a game")
        board.push(move)
    expected = describe(board, source["seed"])
    if any(source[key] != value for key, value in expected.items()):
        raise ValueError("Source history or FEN mismatch")
    return checked(source["fen"])
