"""Random legal games with deliberate faults, compared with the known truth.

The truth is the list of moves that python-chess played. The tracker sees only
piece placements, sometimes repeated, wrong, late or missing.
"""

import random
from collections import Counter
from dataclasses import dataclass, field

import chess
import numpy as np

from chessvision.live.models import State as Visual

from .events import Decision, Observation
from .fen_manager import parse, text_of
from .settings import TrackingSettings
from .tracker import Sync, Tracker

FAULTS = (
    "duplicate frame", "same board again", "late frame", "wrong piece",
    "missing piece", "missing king", "board lost", "one position missed",
    "many positions missed", "one step back", "several steps back",
    "jump and return", "other move played",
)  # fmt: skip
PROMOTIONS = (
    "4k3/P6P/8/8/8/8/p6p/4K3 w - - 0 1",
    "1n2k1n1/P6P/8/8/8/8/p6p/1N2K1N1 b - - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
)


def kind(board: chess.Board, move: chess.Move) -> str:
    if board.is_kingside_castling(move):
        return "castling short"
    if board.is_queenside_castling(move):
        return "castling long"
    if board.is_en_passant(move):
        return "en passant"
    if move.promotion:
        return f"promotion to {chess.piece_name(move.promotion)}"
    return "capture" if board.is_capture(move) else "quiet"


def random_line(rng: random.Random, plies: int, fen: str = chess.STARTING_FEN):
    """Legal moves with rare kinds preferred, so that they really occur."""
    board, moves = chess.Board(fen), []
    for _ in range(plies):
        legal = sorted(board.legal_moves, key=chess.Move.uci)
        if not legal:
            break
        weights = [
            25 if (k := kind(board, m)).startswith(("castling", "en", "promotion"))
            else 2 if k == "capture" else 1
            for m in legal
        ]  # fmt: skip
        move = rng.choices(legal, weights)[0]
        moves.append(move)
        board.push(move)
    return moves


@dataclass
class Truth:
    """The real game: a path of moves from the start."""

    fen: str
    path: tuple[str, ...] = ()

    def board(self) -> chess.Board:
        board = chess.Board(self.fen)
        for uci in self.path:
            board.push_uci(uci)
        return board


@dataclass
class Result:
    counts: Counter = field(default_factory=Counter)
    kinds: Counter = field(default_factory=Counter)
    faults: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)
    single: list = field(default_factory=list)  # Milliseconds.
    recovery: list = field(default_factory=list)
    tried: list = field(default_factory=list)


class Runner:
    """One game. It feeds readings and judges every accepted transition."""

    def __init__(self, fen, rng, result: Result, settings=None):
        self.rng, self.result = rng, result
        self.tracker = Tracker(settings or TrackingSettings())
        self.truth = Truth(fen)
        self.known = {(): text_of(chess.Board(fen))}  # Paths that were shown.
        self.id, self.time = 0, 0.0
        self.cause = "no fault"
        self.tracker.set_fen(fen)
        self.show()

    def path(self) -> tuple[str, ...]:
        tree = self.tracker.tree
        way = tree.path(self.tracker.current)[1:]
        return tuple(tree[n].record.uci for n in way)

    def send(self, placement: str) -> Decision | None:
        self.id += 1
        self.time += 0.4
        self.tracker.look(Visual.STABLE, self.time)
        decision = self.tracker.observe(Observation(self.id, self.time, placement, 1.0))
        if decision:
            if decision.stage == "recovery":
                self.result.recovery.append(decision.milliseconds)
                self.result.tried.append(decision.tried)
            else:
                self.result.single.append(decision.milliseconds)
        return decision

    def note(self, what: str, detail="") -> None:
        self.result.counts[what] += 1
        if detail and len(self.result.examples) < 40:
            self.result.examples.append(f"{self.cause}: {what}: {detail}")

    def show(self, expect_known=True) -> None:
        """Show the true position and compare the complete state."""
        board, c = self.truth.board(), self.result.counts
        decision = self.send(board.board_fen())
        tracker = self.tracker
        c["true positions shown"] += 1
        if tracker.sync is Sync.AMBIGUOUS:
            c["ambiguous, user asked"] += 1
            if not self._ask():
                self.note("ambiguous without the truth", self.truth.board().fen())
                self._repair()
            return
        if tracker.sync is not Sync.SYNCED:
            c["unexplained true position"] += 1
            return
        node = tracker.tree[tracker.current]
        if decision and decision.result == "accepted":
            c["accepted transitions"] += 1
        if self.path() == self.truth.path and node.position.full_fen == text_of(board):
            if decision and decision.result == "accepted":
                c["accepted and correct"] += 1
            self.known[self.truth.path] = node.position.fen
            return
        same = [
            p for p, fen in self.known.items() if fen.split()[0] == board.board_fen()
        ]
        if same:
            what = "accepted another occurrence of the same pieces"
        else:
            what = "accepted a shorter explanation"
        self.note(what, f"{self.path()[-2:]} instead of {self.truth.path[-2:]}")
        self._repair()

    def _ask(self) -> bool:
        """Play the user who knows what happened."""
        tree, want = self.tracker.tree, self.truth.path
        for n, option in enumerate(self.tracker.options):
            way = tuple(tree[i].record.uci for i in tree.path(option.node)[1:])
            if way + option.moves == want:
                self.tracker.choose(n)
                self.known[want] = self.tracker.tree[self.tracker.current].position.fen
                return True
        return False

    def _repair(self) -> None:
        """Put the tracker on the true path, so that later errors are new ones."""
        tree = self.tracker.tree
        node = tree.path(self.tracker.current)[0]
        for uci in self.truth.path:
            node = tree.play(node, uci)
        self.tracker._arrive(node)
        self.known[self.truth.path] = tree[node].position.fen

    def bad(self, placement: str, name: str) -> None:
        """A wrong reading. The game must stay where it is."""
        before = self.path()
        self.send(placement)
        c = self.result.counts
        c["wrong readings shown"] += 1
        if self.tracker.sync is Sync.SYNCED:
            self.note("wrong reading accepted", f"{name} {placement}")
            self._repair()
        elif self.path() != before:
            self.note("wrong reading changed the game", placement)
        else:
            c["wrong readings kept out"] += 1

    def fault(self, name: str, rest: list) -> int:
        """Apply one fault. Returns how many true moves it consumed."""
        rng, tracker, truth = self.rng, self.tracker, self.truth
        self.result.faults[name] += 1
        self.cause = name
        size, before = len(tracker.tree), self.path()
        placement = truth.board().board_fen()
        board = chess.BaseBoard(placement)
        others = [
            s for s in chess.SQUARES
            if (p := board.piece_at(s)) and p.piece_type != chess.KING
        ]  # fmt: skip
        if name == "duplicate frame":
            tracker.observe(Observation(self.id, self.time, placement, 1.0))
        elif name == "same board again":
            self.send(placement)
        elif name == "late frame":
            old = chess.STARTING_BOARD_FEN
            tracker.observe(Observation(self.id - 1, self.time - 0.2, old, 1.0))
        elif name == "wrong piece" and others:
            square = rng.choice(others)
            piece = board.piece_at(square)
            kinds = [k for k in range(2, 6) if k != piece.piece_type]
            board.set_piece_at(square, chess.Piece(rng.choice(kinds), piece.color))
            self.bad(board.board_fen(), name)
        elif name == "missing piece" and others:
            board.remove_piece_at(rng.choice(others))
            self.bad(board.board_fen(), name)
        elif name == "missing king":
            board.remove_piece_at(board.king(rng.random() < 0.5))
            self.bad(board.board_fen(), name)
        elif name == "board lost":
            self.time += 1
            tracker.look(Visual.LOST, self.time)
        elif name == "one position missed" and len(rest) >= 2:
            truth.path += tuple(m.uci() for m in rest[:2])
            self.show()
            return 2
        elif name == "many positions missed" and len(rest) >= 6:
            back, count = truth.path, rng.randint(3, 6)
            truth.path += tuple(m.uci() for m in rest[:count])
            self.show()
            if tracker.sync is Sync.SYNCED:
                return count
            truth.path = back  # The user goes back to the last common position.
        elif name == "one step back" and truth.path:
            forward, truth.path = truth.path, truth.path[:-1]
            if truth.path in self.known:
                self.show()
            truth.path = forward
        elif name in ("several steps back", "jump and return") and truth.path:
            forward = truth.path
            choices = [p for p in self.known if p == forward[: len(p)]]
            truth.path = rng.choice(choices)
            self.show()
            if name == "several steps back":
                while len(truth.path) < len(forward) - 1:
                    truth.path = forward[: len(truth.path) + 1]
                    self.show()
            truth.path = forward
        elif name == "other move played" and truth.path:
            forward = truth.path
            if forward[:-1] in self.known:
                truth.path = forward[:-1]
                self.show()
                legal = [m.uci() for m in truth.board().legal_moves]
                legal = sorted(m for m in legal if m != forward[-1])
                if legal:
                    truth.path += (rng.choice(legal),)
                    self.show()
                truth.path = forward
        if name in FAULTS[:3] and (len(tracker.tree), self.path()) != (size, before):
            self.note("repeated or late frame changed the game", name)
        self.show()
        return 0


def _numbers(values) -> dict:
    if not values:
        return dict(count=0)
    a = np.asarray(values)
    return dict(
        count=len(a),
        median=round(float(np.median(a)), 3),
        p95=round(float(np.percentile(a, 95)), 3),
        worst=round(float(a.max()), 3),
    )


def stress(games=200, plies=80, rate=0.25, seed=2026, settings=None) -> dict:
    """rate is the probability of a fault before a move."""
    result, rng = Result(), random.Random(seed)
    shown = 0
    for number in range(games):
        fen = chess.STARTING_FEN if number % 4 else rng.choice(PROMOTIONS)
        moves = random_line(rng, plies, fen)
        runner = Runner(fen, rng, result, settings)
        i = 0
        while i < len(moves):
            if rng.random() < rate:
                used = runner.fault(rng.choice(FAULTS), moves[i:])
                i += used
                shown += used
                if i >= len(moves):
                    break
            board = runner.truth.board()
            result.kinds[kind(board, moves[i])] += 1
            runner.truth.path += (moves[i].uci(),)
            runner.cause = "no fault"
            runner.show()
            i, shown = i + 1, shown + 1
        if runner.path() == runner.truth.path:
            result.counts["games finished in the true position"] += 1
        runner.tracker.tree.verify()
        parse(runner.tracker.snapshot().position.full_fen)
    c = result.counts
    return dict(
        source="random legal games as piece placements, no pictures",
        seed=seed,
        games=games,
        half_moves=shown,
        fault_rate=rate,
        faults=dict(sorted(result.faults.items())),
        move_kinds=dict(sorted(result.kinds.items())),
        results=dict(sorted(c.items())),
        milliseconds=dict(
            one_move=_numbers(result.single), recovery=_numbers(result.recovery)
        ),
        moves_applied_per_recovery=_numbers(result.tried),
        examples=result.examples,
    )
