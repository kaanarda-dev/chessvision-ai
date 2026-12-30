"""The logical state machine. Deterministic for given observations and times.

It never touches the network, the window or files. A reading is explained by
the smallest story that fits: nothing changed, one legal move, one step back,
a known earlier position, and only then two missed moves or a new branch.
"""

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

import chess

from chessvision.live.models import State as Visual

from . import pgn_exporter
from .board_converter import difference, names, signature_of, turned
from .events import Candidate, Decision, Event, Kind, Observation, Option, Partial
from .fen_manager import (
    STANDARD,
    FenError,
    Position,
    from_placement,
    hypotheses,
    parse,
    supply,
)
from .game_state import ASSISTED, RECOVERED, SEEN, GameTree, Node
from .move_detector import Match, Trace, after, detect
from .recovery import Budget, branches, two_plies
from .settings import TrackingSettings

START = chess.STARTING_BOARD_FEN
LOG = 5000


class Tracking(StrEnum):
    UNINITIALIZED = "UNINITIALIZED"
    WAITING_FOR_BOARD = "WAITING_FOR_BOARD"
    WAITING_FOR_STABILITY = "WAITING_FOR_STABILITY"
    POSITION_RECOGNIZED = "POSITION_RECOGNIZED"
    TRACKING = "TRACKING"
    MOVE_DETECTED = "MOVE_DETECTED"
    AMBIGUOUS = "AMBIGUOUS"
    RECOVERING = "RECOVERING"
    DESYNCHRONIZED = "DESYNCHRONIZED"
    BOARD_LOST = "BOARD_LOST"
    GAME_OVER = "GAME_OVER"
    PAUSED = "PAUSED"


class Sync(StrEnum):
    """Does the last confirmed picture fit the game? Independent of vision."""

    NONE = "no game"
    SYNCED = "synchronized"
    PENDING = "checking"
    AMBIGUOUS = "several explanations"
    LOST = "no explanation"


@dataclass(frozen=True)
class Row:
    """One half move of the shown line."""

    node: int
    label: str
    san: str
    uci: str
    origin: str
    future: bool
    placement: str
    squares: tuple[str, str]
    fen: str | None = None  # None while any field is unknown.


@dataclass(frozen=True)
class Snapshot:
    """Immutable view of the tracker. The window reads nothing else."""

    state: Tracking
    sync: Sync
    visual: str
    node: Node | None
    rows: tuple[Row, ...]
    root: str | None  # Placement before the first row.
    turn: str | None
    check: bool
    outcome: str | None
    options: tuple[Option, ...]
    seen: str | None  # Last confirmed placement.
    confidence: float | None
    differs: tuple[str, ...]
    hint: str
    event: Event | None
    events: tuple[Event, ...]
    decisions: tuple[Decision, ...]
    counts: dict[str, int]
    games: int
    variations: int
    start: str | None = None  # Complete FEN before the first row, if known.
    unclear: tuple[str, ...] = ()  # Doubtful squares of the present board.
    assist: str = ""  # Why a doubtful board was not explained.
    supported: bool = False  # The doubtful board still fits the game.

    @property
    def position(self) -> Position | None:
        return self.node.position if self.node else None


class Tracker:
    def __init__(
        self,
        settings: TrackingSettings | None = None,
        clock: Callable[[], float] = perf_counter,
    ):
        self.settings, self.clock = settings or TrackingSettings(), clock
        self.visual = Visual.PAUSED
        self.seen: Observation | None = None
        self.last_id, self.last_time, self.now = -1, float("-inf"), 0.0
        self.partial: Partial | None = None  # A doubtful board on screen now.
        self.reset()

    def reset(self) -> None:
        """Forget all games. The caller saves the old session first.

        The last picture stays known, so a new game can start from it.
        """
        self.tree = GameTree()
        self.current: int | None = None
        self.sync = Sync.NONE
        self.options: tuple[Option, ...] = ()
        self._since = self._moved = float("-inf")
        self.hint = self.note = ""
        self.events: deque[Event] = deque(maxlen=500)
        self.decisions: deque[Decision] = deque(maxlen=200)
        self.log: deque[Observation] = deque(maxlen=LOG)
        self.counts: Counter[str] = Counter()

    # Commands of the user.

    def _tell(self, kind: Kind, text: str, observation=None) -> None:
        self.events.append(Event(kind, self.now, text, observation, self.current))
        self.counts[kind.value] += 1

    def _begin(self, position: Position, source: str) -> None:
        """Start another game. Earlier games stay in the session."""
        self.current = self.tree.add_root(position, source)
        self.sync, self.options, self.hint = Sync.SYNCED, (), ""
        self._moved = float("-inf")
        self._tell(Kind.GAME_STARTED, source)
        self._review({self.current})

    def _review(self, roots: set[int] | None = None) -> None:
        """Judge the picture again after the game was changed by hand.

        roots limits the known positions to the games the user just chose, or
        an older game with the same pieces would take over at once.
        """
        if self.seen is not None and self.visual is Visual.STABLE:
            self._judge(self.seen, roots)

    def _current_board(self) -> str:
        """Placement that is on screen right now, never an older one."""
        if self.seen is None or self.visual is not Visual.STABLE:
            raise ValueError("No confirmed board now. Press SPACE, wait for STABLE.")
        return self.seen.placement

    def new_game(self) -> None:
        """From the picture: the standard start, or a position with gaps."""
        placement = self._current_board()
        if placement == START:
            self._begin(STANDARD, "standard start, confirmed by the user")
        else:
            self._begin(from_placement(placement), "seen position without its past")

    def set_fen(self, text: str) -> None:
        """Complete or partial FEN from the user, also for a manual recovery."""
        position = parse(text)
        self._begin(position, "FEN entered by the user")
        if self.seen and self.sync is not Sync.SYNCED:
            self.hint = "The FEN does not fit the seen board yet."

    def load_pgn(self, text: str) -> int:
        """Import a finished game, so that any of its positions is known."""
        roots = pgn_exporter.read_into(self.tree, text)
        self.current, self.sync, self.options = roots[0], Sync.SYNCED, ()
        self._tell(Kind.GAME_STARTED, f"PGN imported, {len(roots)} game(s)")
        self.hint = ""
        self._review(set(roots))
        return len(roots)

    def supply(self, **values: str) -> None:
        """Fill gaps of a start position, for example turn='w'."""
        if self.current is None:
            raise ValueError("There is no game yet")
        position = supply(self.tree[self.current].position, **values)
        self.tree.replace_root(self.current, position)
        text = ", ".join(f"{k} {v}" for k, v in values.items())
        self._tell(Kind.INFORMATION, f"set by the user: {text}")

    def choose(self, index: int) -> None:
        """The user picks one of several explanations."""
        if not 0 <= index < len(self.options):
            raise ValueError("There is no such explanation")
        option, seen = self.options[index], self.seen
        node = option.node
        for n, uci in enumerate(option.moves):
            node = self.tree.play(
                node, uci, time=seen.time, observation=seen.id, origin=RECOVERED,
                shown=n == len(option.moves) - 1,
            )  # fmt: skip
        self._arrive(node)
        self._tell(Kind.SYNCED, f"chosen by the user: {option.text}", seen.id)

    def resynchronize(self) -> None:
        """Accept the seen board as a new start with unknown history."""
        position = from_placement(self._current_board())
        if self.sync is Sync.SYNCED:
            raise ValueError("The game already fits the board")
        self._begin(position, "resynchronized with the seen board")

    # Input from the recognizer.

    def look(self, visual: Visual, now: float, partial: Partial | None = None) -> None:
        """Latest visual state. It never changes the game."""
        self.now = max(self.now, now)
        self.visual, self.partial = visual, partial
        if partial is None:
            self.note = ""
        self.tick(now)

    def tick(self, now: float) -> None:
        self.now = max(self.now, now)
        waited = 1000 * (self.now - self._since)
        if self.sync is Sync.PENDING and waited >= self.settings.grace_ms:
            self.sync = Sync.LOST
            self._tell(Kind.DESYNCHRONIZED, self.hint, self.seen.id)

    def observe(self, observation: Observation) -> Decision | None:
        """One confirmed reading. None for old or repeated frames."""
        if observation.id <= self.last_id or observation.time < self.last_time:
            self.counts["old readings ignored"] += 1
            return None
        self.last_id, self.last_time = observation.id, observation.time
        self.now = max(self.now, observation.time)
        self.counts["readings"] += 1
        repeated = self.seen and self.seen.placement == observation.placement
        self.seen = observation
        if repeated and self.sync is not Sync.NONE:
            self.counts["repeated readings"] += 1
            return None
        self.log.append(observation)
        return self._judge(observation)

    def _fits(self, placement: str) -> bool:
        """Nothing that was read with a high score speaks against it."""
        part = self.partial
        return not part.sure & difference(
            signature_of(part.placement), signature_of(placement)
        )

    @property
    def supported(self) -> bool:
        """The doubtful board on screen still shows the current position."""
        part = self.partial
        return (
            part is not None
            and self.current is not None
            and self.sync is Sync.SYNCED
            and (64 - part.visible.bit_count()) <= self.settings.max_hidden
            and self._fits(self.tree[self.current].position.placement)
        )

    def assist(self, part: Partial) -> Decision | None:
        """Explain a doubtful board that rested, for example below a badge.

        A legal move is accepted only if all squares it changes are visible, no
        square read with a high score speaks against it, and no other legal move
        or known position passes the same test. No engine is involved.
        """
        if part.id <= self.last_id or part.time < self.last_time:
            self.counts["old readings ignored"] += 1
            return None
        self.now = max(self.now, part.time)
        self.partial, self.note = part, ""
        self.counts["doubtful readings"] += 1
        if self.current is None or not self.settings.assist:
            return None
        hidden = 64 - part.visible.bit_count()
        if hidden > self.settings.max_hidden:
            self.note = f"Board partially obstructed, {hidden} squares are unclear."
            return None
        node = self.tree[self.current]
        if self._fits(node.position.placement):
            if self.sync is not Sync.SYNCED:
                self._arrive(node.id)
                self._tell(Kind.SYNCED, "the visible squares fit the game", part.id)
            return None
        start, trace = self.clock(), Trace()
        base, raw = signature_of(node.position.placement), signature_of(part.placement)
        trace.changed = difference(base, raw)
        found: set[str] = set()
        seen: set[str] = set()

        def consider(name: str, placement: str, target) -> None:
            changed, against = difference(base, target), difference(raw, target)
            reason = ""
            if wrong := against & part.sure:
                reason = "differs on " + " ".join(names(wrong))
            elif changed & ~part.visible:
                reason = "not visible: " + " ".join(names(changed & ~part.visible))
            else:
                found.add(placement)
            trace.candidates.append(Candidate(name, reason))

        for board in hypotheses(node.position):
            for move in board.legal_moves:
                if move.uci() in seen:
                    continue
                seen.add(move.uci())
                trace.tried += 1
                target = after(board, move)
                copy = board.copy(stack=False)
                copy.push(move)
                consider(move.uci(), copy.board_fen(), target)
        for other in sorted(self.tree.tree_of(node.id) - {node.id}):
            placement = self.tree[other].position.placement
            if placement not in found:
                consider(f"to {self.name(other)}", placement, signature_of(placement))
        trace.candidates.sort(key=lambda c: bool(c.reason))
        if len(found) == 1:
            self.last_id, self.last_time = part.id, part.time
            seen_as = Observation(
                part.id, part.time, found.pop(), part.confidence, part.unclear, True
            )
            self.seen = seen_as
            self.log.append(seen_as)
            return self._judge(seen_as)
        covered = sum(c.reason.startswith("not visible") for c in trace.candidates)
        if covered:
            what = "Multiple legal candidates" if covered > 1 else "One legal candidate"
            self.note = f"{what}, but the squares of the move are covered."
        else:
            self.note = "No single legal move fits the visible squares."
        decision = Decision(
            Observation(
                part.id, part.time, part.placement, part.confidence, part.unclear
            ),
            node.position.describe(),
            names(trace.changed),
            tuple(trace.candidates),
            "doubtful board",
            "unconfirmed",
            (),
            self.note,
            (),
            (),
            None,
            self.sync.value,
            trace.tried,
            1000 * (self.clock() - start),
        )
        self.decisions.append(decision)
        return decision

    # Decisions.

    def _arrive(self, node: int) -> None:
        self.tree.visit(node)
        self.current = node
        self.sync, self.options, self.hint = Sync.SYNCED, (), ""

    def _judge(self, seen: Observation, roots=None) -> Decision:
        start, trace = self.clock(), Trace()
        before = None if self.current is None else self.tree[self.current].position
        stage, result, reason, accepted, also = self._explain(seen, trace, roots)
        now = None if self.current is None else self.tree[self.current].position
        spent = 1000 * (self.clock() - start)
        decision = Decision(
            seen,
            before.describe() if before else None,
            names(trace.changed),
            tuple(trace.candidates),
            stage,
            result,
            accepted,
            reason,
            self.options,
            also,
            now.describe() if now and result == "accepted" else None,
            self.sync.value,
            trace.tried,
            spent,
        )
        self.decisions.append(decision)
        return decision

    def _explain(self, seen: Observation, trace: Trace, roots=None):
        """Returns stage, result, reason, accepted moves, weaker explanations."""
        try:
            from_placement(seen.placement)
        except FenError as exc:
            return self._refuse(seen, trace, str(exc))
        if self.current is None:
            self.sync = Sync.NONE
            self.hint = "Press W to start a game from this board."
            return "start", "recognized", "No game has been started", (), ()
        node = self.tree[self.current]
        if node.position.placement == seen.placement:
            if self.sync is not Sync.SYNCED:
                self._arrive(node.id)
                self._tell(Kind.SYNCED, "the board fits the game again", seen.id)
            return "same", "unchanged", "Same pieces as the last position", (), ()
        matches = detect(node.position, seen.placement, trace)
        places = [n for n in self.tree.places.get(seen.placement, []) if n != node.id]
        if roots is not None:
            places = [n for n in places if self.tree.path(n)[0] in roots]
        if places:
            # The same pieces in another game of the session are weaker evidence.
            family = self.tree.tree_of(node.id)
            places = [n for n in places if n in family] or places
        back = node.parent if node.parent in places else None
        if len(matches) == 1 and back is None:
            other = tuple(
                f"jump to {self.name(n)}"
                for n in places
                if self.tree[n].parent != node.id
            )
            return self._move(seen, matches[0], other)
        if not matches and back is not None:
            other = tuple(f"jump to {self.name(n)}" for n in places if n != back)
            return self._jump(seen, back, Kind.UNDO, "one step back", other)
        if not matches and len(places) == 1:
            return self._jump(seen, places[0], Kind.JUMP, "known position", ())
        options = [Option(node.id, (m.move.uci(),), m.san) for m in matches]
        options += [Option(n, (), f"back to {self.name(n)}") for n in places]
        if options:
            return self._ask(seen, options, "history", trace)
        return self._recover(seen, node, trace)

    def _recover(self, seen: Observation, node: Node, trace: Trace):
        if not self.settings.recovery:
            return self._doubt(seen, "one move", "No legal move gives this board")
        budget = Budget(
            self.settings.max_candidates, self.settings.max_search_ms, self.clock
        )
        pairs = two_plies(node.position, seen.placement, budget)
        family = self.tree.tree_of(node.id) - {node.id}
        others = ((n, self.tree[n].position) for n in sorted(family))
        single = branches(others, seen.placement, budget)
        trace.tried += budget.used
        if budget.exhausted:
            self.counts["searches stopped by the limit"] += 1
            return self._doubt(seen, "recovery", "The search limit was reached")
        options = [
            Option(node.id, (a.move.uci(), b.move.uci()), f"{a.san} {b.san}")
            for a, b in pairs
        ]
        options += [
            Option(n, (m.move.uci(),), f"{m.san} after {self.name(n)}")
            for n, m in single
        ]
        if len(options) > 1:
            return self._ask(seen, options, "recovery", trace)
        if not options:
            return self._doubt(
                seen, "recovery", "No one or two legal moves give this board"
            )
        if pairs:
            first, second = pairs[0]
            middle = self.tree.add_move(
                node.id, first, seen.time, seen.id, RECOVERED, shown=False
            )
            last = self.tree.add_move(middle, second, seen.time, seen.id, RECOVERED)
            reason = "Exactly one pair of legal moves fits. The first was not seen."
        else:
            parent, match = single[0]
            last = self.tree.add_move(parent, match, seen.time, seen.id, RECOVERED)
            reason = f"Only one legal move after {self.name(parent)} fits."
        self._arrive(last)
        self._moved = self.now
        self._tell(Kind.RECOVERED, options[0].text, seen.id)
        return "recovery", "accepted", reason, options[0].moves, ()

    def _move(self, seen: Observation, match: Match, also: tuple[str, ...]):
        old = self.tree.child(self.current, match.move.uci())
        origin = ASSISTED if seen.assisted else SEEN
        node = self.tree.add_move(self.current, match, seen.time, seen.id, origin)
        self._arrive(node)
        self._moved = self.now
        kind = Kind.ASSISTED if seen.assisted else Kind.MOVE
        self._tell(kind if old is None else Kind.FORWARD, match.san, seen.id)
        if also:
            self.hint = f"The same pieces were also seen before: {also[0]}."
        reason = "Exactly one legal move gives this board"
        if seen.assisted:
            unclear = " ".join(seen.unclear)
            reason = f"Only one legal move fits all visible squares. Unclear: {unclear}"
        return "one move", "accepted", reason, (match.move.uci(),), also

    def _jump(self, seen, node: int, kind: Kind, reason: str, also):
        self._arrive(node)
        self._moved = float("-inf")
        self._tell(kind, f"to {self.name(node)}", seen.id)
        if also:
            self.hint = f"The same pieces occur more than once: {also[0]}."
        return "history", "accepted", f"{reason}: {self.name(node)}", (), also

    def _ask(self, seen: Observation, options, stage: str, trace: Trace):
        self.sync, self.options = Sync.AMBIGUOUS, tuple(options[:9])
        self.hint = "Choose one explanation with J and ENTER, or click it."
        if len(options) > 9:
            self.hint = f"{len(options)} explanations, the first 9 are listed."
        self._tell(Kind.AMBIGUOUS, f"{len(options)} explanations", seen.id)
        return stage, "ambiguous", f"{len(options)} explanations fit", (), ()

    def _doubt(self, seen: Observation, stage: str, reason: str):
        """Maybe an animation. It becomes DESYNCHRONIZED if it stays."""
        self.options = ()
        self.hint = reason + "."
        if self._turned(seen.placement):
            self.hint = "The board looks turned around. Press O."
        if self.sync is not Sync.LOST:
            if self.sync is not Sync.PENDING:
                self._since = self.now
            self.sync = Sync.PENDING
        self._tell(Kind.UNEXPLAINED, self.hint, seen.id)
        return stage, "unexplained", self.hint, (), ()

    def _refuse(self, seen: Observation, trace: Trace, reason: str):
        """The network saw something that no legal game contains."""
        if self.current is not None:
            known = signature_of(self.tree[self.current].position.placement)
            trace.changed = difference(known, signature_of(seen.placement))
        if self._turned(seen.placement):
            reason = "The board looks turned around. Press O"
        self.hint = f"Seen board refused: {reason}."
        self._tell(Kind.REJECTED, reason, seen.id)
        if self.current is not None and self.sync is not Sync.LOST:
            if self.sync is not Sync.PENDING:
                self._since = self.now
            self.sync = Sync.PENDING
        self.options = ()
        return "legality", "rejected", reason, (), ()

    def _turned(self, placement: str) -> bool:
        if self.current is None:
            return turned(placement) == START
        position, other = self.tree[self.current].position, turned(placement)
        return other in self.tree.places or bool(detect(position, other))

    # Output.

    def name(self, identifier: int) -> str:
        """'12. Nf3', '12... c5' or 'start'."""
        record = self.tree[identifier].record
        if record is None:
            return "start"
        number = "?" if record.number is None else record.number
        return f"{number}{'.' if record.side == 'white' else '...'} {record.san}"

    def _repeated(self, node: Node) -> int:
        """How often this position is known to have occurred on the way here."""
        if node.position.full_fen is None:
            return 1
        path = [self.tree[n].position.full_fen for n in self.tree.path(node.id)]
        keys = [" ".join(f.split()[:4]) for f in path if f is not None]
        return keys.count(keys[-1])

    def _outcome(self, node: Node) -> str | None:
        """Only results that follow from what is known for certain."""
        position = node.position
        if {"turn", "en_passant"} & position.unknown:
            return None
        board = position.board()
        if board.is_checkmate():
            return "0-1 checkmate" if board.turn else "1-0 checkmate"
        if board.is_stalemate():
            return "1/2-1/2 stalemate"
        if board.is_insufficient_material():
            return "1/2-1/2 insufficient material"
        if "halfmove" not in position.unknown and board.is_seventyfive_moves():
            return "1/2-1/2 75 moves without progress"
        if self._repeated(node) >= 5:
            return "1/2-1/2 fivefold repetition"
        return None

    def state(self, outcome: str | None = None) -> Tracking:
        """One word for the user from the visual and the logical state."""
        game = self.current is not None
        if self.visual is Visual.PAUSED:
            return Tracking.PAUSED
        if self.visual in (Visual.LOST, Visual.SEARCHING):
            return Tracking.BOARD_LOST if game else Tracking.WAITING_FOR_BOARD
        if self.sync is Sync.AMBIGUOUS:
            return Tracking.AMBIGUOUS
        if self.sync is Sync.LOST:
            return Tracking.DESYNCHRONIZED
        if outcome and self.sync is Sync.SYNCED:
            return Tracking.GAME_OVER  # A result badge must not undo the result.
        if self.visual is not Visual.STABLE and not self.supported:
            return Tracking.WAITING_FOR_STABILITY
        if not game:
            if self.seen:
                return Tracking.POSITION_RECOGNIZED
            return Tracking.UNINITIALIZED
        if self.sync is Sync.PENDING:
            return Tracking.RECOVERING
        if 1000 * (self.now - self._moved) < self.settings.moved_ms:
            return Tracking.MOVE_DETECTED
        return Tracking.TRACKING

    def rows(self) -> tuple[Row, ...]:
        if self.current is None:
            return ()
        line = self.tree.line(self.current)
        here = line.index(self.current)
        out = []
        for i, identifier in enumerate(line[1:], 1):
            node = self.tree[identifier]
            r = node.record
            out.append(
                Row(
                    identifier,
                    self.name(identifier).split()[0],
                    r.san,
                    r.uci,
                    r.origin,
                    i > here,
                    node.position.placement,
                    (r.source, r.target),
                    node.position.full_fen,
                )
            )
        return tuple(out)

    def snapshot(self) -> Snapshot:
        node = None if self.current is None else self.tree[self.current]
        turn, check, outcome, differs = None, False, None, ()
        if node:
            turn = {"w": "white", "b": "black", None: None}[node.position.field("turn")]
            board = node.position.board()
            check = turn is not None and board.is_check()
            outcome = self._outcome(node)
            if self.seen:
                a = signature_of(node.position.placement)
                differs = names(difference(a, signature_of(self.seen.placement)))
        branching = sum(max(0, len(c) - 1) for c in self.tree.children.values())
        root = None if node is None else self.tree.path(node.id)[0]
        return Snapshot(
            self.state(outcome),
            self.sync,
            self.visual.value,
            node,
            self.rows(),
            None if root is None else self.tree[root].position.placement,
            turn,
            check,
            outcome,
            self.options,
            self.seen.placement if self.seen else None,
            self.seen.confidence if self.seen else None,
            differs,
            self.hint,
            self.events[-1] if self.events else None,
            tuple(self.events),
            tuple(self.decisions),
            dict(self.counts),
            sum(n.parent is None for n in self.tree.nodes),
            branching,
            None if root is None else self.tree[root].position.full_fen,
            () if self.partial is None else self.partial.unclear,
            self.note,
            self.supported,
        )


__all__ = ["Snapshot", "Sync", "Tracker", "Tracking"]
