"""Immutable records that the tracker hands to the window and to files."""

from dataclasses import dataclass
from enum import StrEnum


class Kind(StrEnum):
    GAME_STARTED = "game started"
    MOVE = "move"
    RECOVERED = "recovered move"
    ASSISTED = "assisted move"
    FORWARD = "forward"
    UNDO = "undo"
    JUMP = "jump"
    SYNCED = "synchronized"
    AMBIGUOUS = "ambiguous"
    UNEXPLAINED = "unexplained"
    DESYNCHRONIZED = "desynchronized"
    REJECTED = "rejected"
    INFORMATION = "information"


ERRORS = {Kind.AMBIGUOUS, Kind.DESYNCHRONIZED, Kind.REJECTED}


@dataclass(frozen=True)
class Event:
    kind: Kind
    time: float
    text: str
    observation: int | None = None
    node: int | None = None


@dataclass(frozen=True)
class Observation:
    """One confirmed reading. id is the frame number, time in seconds."""

    id: int
    time: float
    placement: str
    confidence: float | None = None
    unclear: tuple[str, ...] = ()  # Squares that were not read without doubt.
    assisted: bool = False  # Completed by the only legal move that fits.


@dataclass(frozen=True)
class Partial:
    """A doubtful reading that rested. Bitboards use the squares of chess.

    placement is the unchanged reading. visible squares passed all checks, sure
    squares were at least read with a high score.
    """

    id: int
    time: float
    placement: str
    visible: int
    sure: int
    unclear: tuple[str, ...] = ()
    confidence: float | None = None


@dataclass(frozen=True)
class Candidate:
    """A legal move that was considered. reason is empty if it fits."""

    uci: str
    reason: str

    @property
    def fits(self) -> bool:
        return not self.reason


@dataclass(frozen=True)
class Option:
    """One explanation of an observation: walk to a node, then play moves."""

    node: int
    moves: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Decision:
    """Everything that led to one result, for the inspector."""

    observation: Observation
    before: str | None
    changed: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    stage: str
    result: str
    accepted: tuple[str, ...]
    reason: str
    options: tuple[Option, ...]
    also: tuple[str, ...]  # Weaker explanations that were not chosen.
    fen_after: str | None
    state: str
    tried: int
    milliseconds: float
