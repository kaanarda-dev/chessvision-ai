"""Local session files. They hold moves and piece placements, no pictures."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import chessvision
from chessvision.dataset import manifest as io

from .events import Event, Kind, Observation
from .fen_manager import FIELDS, Position, problems
from .game_state import MoveRecord, Node
from .tracker import Sync, Tracker

FORMAT = 1


def folder() -> Path:
    """Outside the repository when the project uses LOCALAPPDATA."""
    return io.default_root().parent / "sessions"


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _position(position: Position) -> dict:
    return dict(
        fen=position.fen,
        unknown=[f for f in FIELDS if f in position.unknown],
        assumed=position.assumed,
    )


def dump(tracker: Tracker) -> dict:
    tree = tracker.tree
    return dict(
        format=FORMAT,
        chessvision=chessvision.__version__,
        saved_at=datetime.now().isoformat(timespec="seconds"),
        current=tracker.current,
        preferred=[[a, b] for a, b in tree.preferred.items()],
        nodes=[
            dict(
                parent=n.parent,
                position=_position(n.position),
                move=asdict(n.record) if n.record else None,
                source=n.source,
            )
            for n in tree.nodes
        ],
        events=[asdict(e) for e in tracker.events],
        observations=[asdict(o) for o in tracker.log],
        counts=dict(tracker.counts),
    )


def restore(tracker: Tracker, data: dict) -> None:
    """Rebuild and verify every move. A broken file leaves the tracker as is."""
    fresh = Tracker(tracker.settings, tracker.clock)
    try:
        if data["format"] != FORMAT:
            raise ValueError("Unknown session format")
        tree = fresh.tree
        for i, row in enumerate(data["nodes"]):
            raw = row["position"]
            position = Position(raw["fen"], frozenset(raw["unknown"]), raw["assumed"])
            if problems(position.board()) or position.unknown - set(FIELDS):
                raise ValueError(f"Position {i} is impossible")
            parent = row["parent"]
            if (parent is None) != (row["move"] is None) or (
                parent is not None and not 0 <= parent < i
            ):
                raise ValueError(f"Position {i} has no valid parent")
            record = MoveRecord(**row["move"]) if row["move"] else None
            tree._add(Node(i, parent, position, record, row["source"]))
            if parent is not None:
                tree.children[parent].append(i)
        tree.verify()
        for a, b in data["preferred"]:
            if b not in tree.children[a]:
                raise ValueError("Broken line of moves")
            tree.preferred[a] = b
        current = data["current"]
        if current is not None and not 0 <= current < len(tree):
            raise ValueError("Unknown current position")
        fresh.current = current
        for row in data["events"]:
            fresh.events.append(Event(**row | dict(kind=Kind(row["kind"]))))
        for row in data["observations"]:
            unclear = tuple(row.get("unclear", ()))
            fresh.log.append(Observation(**row | dict(unclear=unclear)))
        fresh.counts.update(data["counts"])
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Not a valid session: {exc!r}") from exc
    # Times and frame numbers of another run mean nothing now.
    fresh.sync = Sync.NONE if current is None else Sync.SYNCED
    for name in ("visual", "seen", "now", "last_id", "last_time"):
        setattr(fresh, name, getattr(tracker, name))
    tracker.__dict__.update(fresh.__dict__)
    if current is not None:
        tracker._review()


def save(tracker: Tracker, root: Path | None = None) -> Path:
    path = (root or folder()) / stamp() / "session.json"
    io.write(path, dump(tracker))
    return path


def load(tracker: Tracker, path: Path) -> None:
    try:
        data = io.read(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    restore(tracker, data)


def saved(root: Path | None = None, limit: int = 20) -> list[Path]:
    """Newest first."""
    root = root or folder()
    found = sorted(root.glob("*/session.json"), reverse=True) if root.is_dir() else []
    return found[:limit]


def summary(path: Path) -> str:
    try:
        data = io.read(path)
        nodes = data["nodes"]
        moves = sum(n["move"] is not None for n in nodes)
        saved_at = data["saved_at"].replace("T", " ")
        return f"{saved_at}   {moves} moves, {len(nodes) - moves} game(s)"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return f"{path.parent.name}   unreadable"


def export(tracker: Tracker, root: Path | None = None) -> Path:
    from .pgn_exporter import write

    if tracker.current is None:
        raise ValueError("There is no game to export")
    path = (root or folder()) / "exports" / f"{stamp()}.pgn"
    io.atomic(path, write(tracker.tree, tracker.current).encode())
    return path
