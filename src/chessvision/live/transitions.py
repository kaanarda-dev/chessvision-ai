"""Drawn frame sequences with a known position for every frame."""

from dataclasses import dataclass, replace

import chess

from .scenes import Scene

FPS = 30
SETTLED = 24  # Frames, 800 ms.
MIDDLE = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"


@dataclass(frozen=True)
class Step:
    """settled is the position to confirm. allowed may be shown as confirmed."""

    scene: Scene
    settled: str | None
    allowed: tuple[str, ...]
    epoch: int = 0


def after(fen: str, *moves: str) -> str:
    """Move pieces on the drawing. Legality does not matter here."""
    board = chess.BaseBoard(fen)
    for move in moves:
        a, b = chess.parse_square(move[:2]), chess.parse_square(move[2:])
        board.set_piece_at(b, board.remove_piece_at(a))
    return board.board_fen()


def rest(scene: Scene, frames=SETTLED, epoch=0) -> list[Step]:
    return [Step(scene, scene.fen, (scene.fen,), epoch)] * frames


def place_of(square: str) -> tuple[int, int]:
    return "abcdefgh".index(square[0]), 8 - int(square[1])


def travel(scene: Scene, move: str, frames: int, path=None, hold=0) -> list[Step]:
    """The piece flies over the board. hold keeps it at the middle of the path."""
    fen, (a, b) = after(scene.fen, move), (move[:2], move[2:])
    piece = chess.BaseBoard(scene.fen).piece_at(chess.parse_square(a))
    names = "pawn knight bishop rook queen king".split()
    name = ("white_" if piece.color else "black_") + names[piece.piece_type - 1]
    points = [place_of(a), *(path or []), place_of(b)]
    where = []
    for i in range(1, frames):
        t = i / frames * (len(points) - 1)
        k, f = int(t), t - int(t)
        (x, y), (u, v) = points[k], points[k + 1]
        where.append((x + (u - x) * f, y + (v - y) * f))
    middle = len(where) // 2
    where[middle:middle] = [where[middle]] * hold
    return [
        Step(
            replace(scene, hidden=(a,), floating=((name, *at),), marked=(a,)),
            None,
            (scene.fen, fen),
        )
        for at in where
    ]


def moved(scene: Scene, move: str) -> Scene:
    return replace(scene, fen=after(scene.fen, move), marked=(move[:2], move[2:]))


def sequences() -> dict[str, list[Step]]:
    """Ten controlled situations, 30 frames per second."""
    base = Scene(fen=MIDDLE, size=640, at=(120, 60))
    gone = replace(base, board=False)
    nothing = [Step(gone, None, ())]
    out = {"stationary": rest(base, 90)}

    steps, scene = rest(base), base
    for move in ("f1c4", "g8f6", "d2d3", "f8c5"):
        steps += travel(scene, move, 6)
        scene = moved(scene, move)
        steps += rest(scene)
    out["regular moves"] = steps

    steps, scene = rest(base), base
    for move in ("f3e5", "c6e5", "d2d4", "e5g4", "d1g4"):
        scene = moved(scene, move)
        steps += rest(scene)
    out["captures, instant"] = steps

    steps, scene = rest(base), base
    for move, path, hold in (
        ("f1b5", [(3.4, 5.1)], 15),
        ("a7a6", [(0.45, 1.6)], 20),
        ("b5a4", [(2.2, 4.7), (1.5, 3.4)], 12),
        ("g8f6", [(4.3, 2.4), (6.6, 3.2)], 12),
        ("e1g1", [(5.5, 6.3)], 25),
    ):
        steps += travel(scene, move, 30, path, hold)
        scene = moved(scene, move)
        steps += rest(scene)
    out["dragging with stops"] = steps

    hidden = replace(base, cover=(2.3, 2.3, 3.4, 2.4))
    out["window over the board"] = (
        rest(base) + [Step(hidden, None, ())] * 30 + rest(base)
    )

    steps = rest(base)
    for size in (600, 560, 520, 580, 700, 820, 744):
        steps += [Step(replace(base, size=size), None, (base.fen,))] * 2
    out["resizing"] = (
        steps + rest(replace(base, size=744)) + rest(replace(base, size=400))
    )

    steps = rest(base)
    for i in range(1, 15):
        shifted = replace(base, at=(120 + 11 * i, 60 + 7 * i))
        steps += [Step(shifted, None, (base.fen,))]
    steps += rest(shifted)
    x, y = shifted.at
    for px in (1, 2, 3):
        steps += rest(replace(base, at=(x + px * (px + 1) // 2, y)))
    out["moving the window"] = steps

    out["disappearance"] = rest(base) + nothing * 60
    other = moved(base, "f1c4")
    out["reappearance"] = rest(base) + nothing * 20 + rest(other)
    black = replace(base, orientation="black")
    out["orientation change"] = rest(base) + rest(black, epoch=1)
    return out
