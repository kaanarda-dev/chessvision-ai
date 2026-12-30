"""Why a board is not confirmed, in words for the window."""

from .board_state import BoardState
from .confidence import CROSSING, DISPLACED, LOW
from .models import State

SEVERAL = 5  # This many unexplained squares are a covered board, not a piece.


def _names(squares) -> str:
    names = [s.square for s in squares]
    return " ".join(names[:5]) + (f" +{len(names) - 5}" if len(names) > 5 else "")


def objections(state: BoardState) -> tuple[str, ...]:
    """The actual reasons, the most telling one first. Empty when confirmed."""
    if state.state is State.STABLE or not state.squares:
        return ()
    out = []
    overlaid = [s for s in state.uncertain if s.grade == "partly"]
    low = [s for s in state.uncertain if LOW in s.uncertain]
    other = [
        s
        for s in state.uncertain
        if s.grade != "partly" and {CROSSING, DISPLACED} & set(s.uncertain)
    ]
    if overlaid:
        out.append(f"Suspected overlay on {_names(overlaid)}")
    if low:
        out.append(f"Low confidence on {_names(low)}")
    if len(other) >= SEVERAL:
        out.append(f"Board partially obstructed: {_names(other)}")
    elif other and state.evidence and state.evidence.steady:
        out.append(f"Something covers or holds a piece near {_names(other)}")
    elif other:
        out.append(f"Moving piece detected near {_names(other)}")
    return tuple(out) or ("Waiting for stable observations",)
