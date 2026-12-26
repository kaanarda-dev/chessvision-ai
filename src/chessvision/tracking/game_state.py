"""The authoritative game: a tree of validated positions that only grows."""

from dataclasses import dataclass, replace

import chess

from .fen_manager import Position, advance, hypotheses
from .move_detector import Match, describe

SEEN, RECOVERED, IMPORTED = "seen", "recovered", "imported"
ASSISTED = "assisted"  # Seen with doubts, only one legal move fits.


@dataclass(frozen=True)
class MoveRecord:
    number: int | None  # None while the full move number is unknown.
    side: str
    source: str
    target: str
    piece: str
    captured: str | None
    promotion: str | None
    uci: str
    san: str
    fen_before: str  # Unknown fields are written as question marks.
    fen_after: str
    time: float | None
    observation: int | None
    origin: str  # seen, assisted, recovered or imported.
    shown: bool  # Whether the resulting board was on screen itself.
    validated: bool = True  # Only legal moves can be created.


@dataclass(frozen=True)
class Node:
    id: int
    parent: int | None
    position: Position
    record: MoveRecord | None = None
    source: str = ""  # Only for roots: how the game began.


class GameTree:
    """Several games (roots) and all variations. Nothing is ever deleted."""

    def __init__(self):
        self.nodes: list[Node] = []
        self.children: dict[int, list[int]] = {}
        self.preferred: dict[int, int] = {}
        self.places: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.nodes)

    def __getitem__(self, identifier: int) -> Node:
        return self.nodes[identifier]

    def _add(self, node: Node) -> int:
        self.nodes.append(node)
        self.children[node.id] = []
        self.places.setdefault(node.position.placement, []).append(node.id)
        return node.id

    def add_root(self, position: Position, source: str) -> int:
        return self._add(Node(len(self.nodes), None, position, None, source))

    def child(self, parent: int, uci: str) -> int | None:
        for identifier in self.children[parent]:
            if self.nodes[identifier].record.uci == uci:
                return identifier
        return None

    def add_move(
        self, parent: int, match: Match, time=None, observation=None, origin=SEEN,
        shown=True,
    ) -> int:  # fmt: skip
        """Append a move, or return the existing child with the same move."""
        if (old := self.child(parent, match.move.uci())) is not None:
            self.preferred[parent] = old
            return old
        if "turn" in self.nodes[parent].position.unknown:
            self._learn_turn(parent, match.side)
        before = self.nodes[parent].position
        number = before.field("fullmove")
        move = match.move
        record = MoveRecord(
            int(number) if number else None,
            "white" if match.side else "black",
            chess.square_name(move.from_square),
            chess.square_name(move.to_square),
            match.piece,
            match.captured,
            chess.piece_symbol(move.promotion) if move.promotion else None,
            move.uci(),
            match.san,
            before.describe(),
            match.position.describe(),
            time,
            observation,
            origin,
            shown,
        )
        identifier = len(self.nodes)
        self._add(Node(identifier, parent, match.position, record))
        self.children[parent].append(identifier)
        self.preferred[parent] = identifier
        return identifier

    def _learn_turn(self, identifier: int, side: bool) -> None:
        """The first move shows whose turn it was."""
        node = self.nodes[identifier]
        board = node.position.board()
        if board.turn != side:
            board.turn, board.ep_square = side, None
        position = replace(
            node.position,
            fen=board.fen(en_passant="legal"),
            unknown=node.position.unknown - {"turn"},
        )
        self.nodes[identifier] = replace(node, position=position)

    def replace_root(self, identifier: int, position: Position) -> None:
        """Complete a start position. Only possible before the first move."""
        node = self.nodes[identifier]
        if node.parent is not None or self.children[identifier]:
            raise ValueError("Only a start position without moves can be completed")
        if position.placement != node.position.placement:
            raise ValueError("The pieces must stay the same")
        self.nodes[identifier] = replace(node, position=position)

    def path(self, identifier: int) -> list[int]:
        """Nodes from the root to this one."""
        out = [identifier]
        while (parent := self.nodes[out[-1]].parent) is not None:
            out.append(parent)
        return out[::-1]

    def line(self, identifier: int) -> list[int]:
        """The path, continued with the last visited moves after it."""
        out = self.path(identifier)
        while (following := self.preferred.get(out[-1])) is not None:
            out.append(following)
        return out

    def visit(self, identifier: int) -> None:
        """Make the way to this node the shown line."""
        way = self.path(identifier)
        for parent, child in zip(way, way[1:], strict=False):
            self.preferred[parent] = child

    def tree_of(self, identifier: int) -> set[int]:
        root = self.path(identifier)[0]
        out, stack = set(), [root]
        while stack:
            out.add(node := stack.pop())
            stack += self.children[node]
        return out

    def play(self, parent: int, uci: str, **details) -> int:
        """Append a move given as text. Raises ValueError if it is illegal."""
        position = self.nodes[parent].position
        for board in hypotheses(position):
            move = chess.Move.from_uci(uci)
            if move in board.legal_moves:
                return self.add_move(parent, describe(board, move, position), **details)
        raise ValueError(f"Illegal move {uci} in {position.describe()}")

    def verify(self) -> None:
        """Recompute every stored move. Raises ValueError on any difference."""
        for node in self.nodes:
            if node.record is None:
                continue
            before = self.nodes[node.parent].position
            move = chess.Move.from_uci(node.record.uci)
            boards = [b for b in hypotheses(before) if move in b.legal_moves]
            if not any(advance(before, b, move) == node.position for b in boards):
                raise ValueError(f"Move {node.id} does not fit its position")
