"""PGN text from validated moves, and PGN import into a game tree."""

import io

import chess
import chess.pgn

from .fen_manager import STANDARD, FenError, Position, problems, text_of
from .game_state import IMPORTED, GameTree
from .move_detector import describe

LIMIT = 20_000  # Half moves per import.


def write(tree: GameTree, node: int) -> str:
    """The whole game around node with all variations.

    The shown line is the main line. Names, event and date stay unknown,
    because a picture does not contain them.
    """
    root = tree.path(node)[0]
    position = tree[root].position
    if not position.complete:
        missing = ", ".join(sorted(position.unknown))
        raise ValueError(f"The start is incomplete ({missing}). Fill the gaps first.")
    board = position.board()
    game = chess.pgn.Game()
    if position.fen != chess.STARTING_FEN:
        game.setup(board)  # Writes the SetUp and FEN headers.
    game.headers["Annotator"] = "ChessVision AI, moves read from a board"
    stack = [(root, game)]
    while stack:
        parent, place = stack.pop()
        first = tree.preferred.get(parent)
        order = sorted(tree.children[parent], key=lambda c: (c != first, c))
        for child in order:
            record = tree[child].record
            following = place.add_variation(chess.Move.from_uci(record.uci))
            if record.origin == "recovered":
                following.comment = "recovered" + ("" if record.shown else ", not seen")
            elif record.origin == "assisted":
                following.comment = "read with doubts, the only legal move that fits"
            stack.append((child, following))
    end = tree.line(node)[-1]
    last = tree[end].position.board()
    if last.is_checkmate() or last.is_stalemate():
        game.headers["Result"] = last.result()
    return str(game) + "\n"


def games(text: str) -> list[chess.pgn.Game]:
    stream, out = io.StringIO(text), []
    while (game := chess.pgn.read_game(stream)) is not None:
        if game.errors:
            raise ValueError(f"The PGN contains an error: {game.errors[0]}")
        if type(game.board()) is not chess.Board or game.board().chess960:
            raise ValueError("Only standard chess is supported")
        if game.next() is not None or "FEN" in game.headers:
            out.append(game)
    if not out:
        raise ValueError("No game with moves was found")
    return out


def read_into(tree: GameTree, text: str) -> list[int]:
    """Add every game with its variations. Nothing is added after an error."""
    found = games(text)
    if sum(sum(1 for _ in g.mainline_moves()) for g in found) > LIMIT:
        raise ValueError("The PGN is too long")
    roots = []
    for game in found:
        board = game.board()
        if bad := problems(board):
            raise FenError("Impossible start: " + ", ".join(bad))
        start = STANDARD if board.fen() == STANDARD.fen else Position(text_of(board))
        root = tree.add_root(start, "imported PGN")
        roots.append(root)
        stack = [(game, root)]
        while stack:
            place, parent = stack.pop()
            position = tree[parent].position
            here = position.board()
            for child in place.variations:
                match = describe(here, child.move, position)
                node = tree.add_move(parent, match, origin=IMPORTED, shown=False)
                stack.append((child, node))
            if place.variations:
                main = tree.child(parent, place.variations[0].move.uci())
                tree.preferred[parent] = main
    return roots
