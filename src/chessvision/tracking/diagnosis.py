"""Compare one saved reading with the game, and repeat it without a screen."""

import json
from dataclasses import replace
from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision.live.board_state import BoardState
from chessvision.live.explain import objections
from chessvision.live.models import Frame, State
from chessvision.live.overlay import Evidence, Grade

from .events import Decision
from .fen_manager import parse
from .service import partial_of
from .settings import TrackingSettings
from .tracker import Snapshot, Tracker

SECONDS, RATE = 2.0, 30


def _comparison(decision: Decision | None) -> dict | None:
    if decision is None:
        return None
    return dict(
        stage=decision.stage,
        result=decision.result,
        reason=decision.reason,
        changed=decision.changed,
        accepted=decision.accepted,
        candidates={c.uci: c.reason or "fits" for c in decision.candidates},
    )


def _name(piece: chess.Piece | None) -> str:
    if piece is None:
        return "empty"
    return f"{chess.COLOR_NAMES[piece.color]} {chess.piece_name(piece.piece_type)}"


def compare(fen: str, state: BoardState, settings: TrackingSettings) -> dict:
    """What the rules say about this reading, whether it rested or not."""
    tracker = Tracker(settings)
    tracker._begin(parse(fen), "diagnosis")
    before = tracker.snapshot()
    if state.evidence is None:
        grades = np.array(
            [Grade.HIDDEN if s.uncertain else Grade.CLEAR for s in state.squares]
        )
        marked = np.zeros(64, bool)
        found = Evidence(np.asarray(state.raw), grades, (), marked)
        state = replace(state, evidence=found)
    decision = tracker.assist(partial_of(state, max(0.0, state.time)))
    after = tracker.snapshot()
    return dict(
        previous=before.position.describe(),
        position=after.position.describe(),
        fits_unchanged=decision is None and after.supported,
        note=after.assist,
        outcome=after.outcome,
        comparison=_comparison(decision),
    )


def describe(snap: Snapshot, state: BoardState, settings: TrackingSettings) -> dict:
    """The tracking part of a diagnostic snapshot."""
    position = snap.position
    out = dict(
        state=snap.state.value,
        agreement=snap.sync.value,
        hint=snap.hint,
        note=snap.assist,
        outcome=snap.outcome,
        previous_validated=position.describe() if position else None,
        last_confirmed_placement=snap.seen,
        last_decision=_comparison(snap.decisions[-1] if snap.decisions else None),
    )
    if position and state.raw is not None and state.squares:
        before = chess.BaseBoard(position.placement)
        out["changed_squares"] = {
            s.square: dict(
                previous_validated=_name(before.piece_at(chess.parse_square(s.square))),
                observed=f"{s.color} {s.piece}" if s.color else "empty",
            )
            for s in state.squares
            if _name(before.piece_at(chess.parse_square(s.square)))
            != (f"{s.color} {s.piece}" if s.color else "empty")
        }
        out["now"] = compare(position.describe(), state, settings)
    return out


def repeat(folder: Path, engine, live, detection, settings: TrackingSettings) -> dict:
    """Read a saved failure again with the present code. No screen, no window."""
    from chessvision.live.recognizer import Recognizer

    data = np.frombuffer((folder / "frame.png").read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No readable frame.png in {folder}")
    saved = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    recognizer = Recognizer(engine, live, detection, saved["orientation"])
    for i in range(round(SECONDS * RATE)):
        state = recognizer.process(Frame(image, i, i / RATE))
    out = dict(
        folder=folder.name,
        saved_state=saved["state"],
        state=state.state.value,
        reasons=objections(state),
        evidence_steady=bool(state.evidence and state.evidence.steady),
        overlays=state.evidence.overlays if state.evidence else (),
        doubtful={
            s.square: dict(
                read=s.top[0][0] if s.top else s.piece,
                best_three=s.top,
                entropy=s.entropy,
                checks=s.uncertain,
                grade=s.grade,
            )
            for s in state.uncertain
        },
    )
    fen = (saved.get("tracking") or {}).get("previous_validated")
    if fen and state.state is not State.STABLE and state.raw is not None:
        out["rules"] = compare(fen, state, settings)
    return out
