"""Reviewed boards outside the repository. Accepted files are never rewritten.

A correction is a new revision. Undo adds an event and deletes nothing, so the
current state is always the replay of one append-only event log.
"""

import json
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision import __version__
from chessvision.dataset import manifest as io
from chessvision.dataset.deduplication import fingerprint
from chessvision.dataset.position_generator import digest
from chessvision.evaluation.real.annotation import START, board_squares, overhang
from chessvision.evaluation.real.importer import read_image

from . import squares as px
from .positions import game_key, legal
from .settings import CATEGORIES, PURPOSES, Settings, default_specialist

FOLDERS = (
    "reference",
    "sessions",
    "raw_boards",
    "verified_boards",
    "square_samples",
    "manifests",
    "reports",
    "previews",
)
START_ID = digest(START)
SMALL_SQUARE = 24


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def categorize(board: chess.Board, orientation: str, marked: list[str]) -> str:
    """Suggestion only. The reviewer can choose another category."""
    if board.board_fen() == START:
        return "start"
    if marked:
        return "highlighted"
    if orientation == "black":
        return "black_bottom"
    if len(board.piece_map()) <= 14:
        return "endgame"
    return "opening" if board.fullmove_number <= 10 else "middlegame"


def encoded(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError("PNG encoding failed")
    return data.tobytes()


def frozen_write(path: Path, data: bytes) -> None:
    """Create a file once. The same bytes are fine, other bytes are refused."""
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite {path.name}")
        return
    io.atomic(path, data)


class Store:
    def __init__(self, root: Path | None = None, settings: Settings | None = None):
        self.root = Path(root) if root else default_specialist()
        self.settings = settings or Settings()

    @property
    def log(self) -> Path:
        return self.root / "manifests" / "events.jsonl"

    def prepare(self) -> None:
        for name in FOLDERS:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    # Sessions

    def open_session(self, purpose="training", note="") -> dict:
        if purpose not in PURPOSES:
            raise ValueError(f"Purpose must be one of: {', '.join(PURPOSES)}")
        self.prepare()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        number = 1
        while (path := self.root / f"sessions/s_{stamp}_{number}.json").exists():
            number += 1
        session = dict(id=path.stem, purpose=purpose, note=note, started_at=now())
        frozen_write(path, json.dumps(session, ensure_ascii=False, indent=2).encode())
        return session

    def session(self, identifier: str) -> dict:
        path = self.root / "sessions" / f"{Path(identifier).name}.json"
        if not path.is_file():
            raise ValueError(f"Unknown session: {identifier}")
        return io.read(path)

    # Event log

    def events(self) -> list[dict]:
        return io.rows(self.log) if self.log.is_file() else []

    def _append(self, **event) -> dict:
        event = dict(at=now(), **event)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf8", newline="") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def _live(self) -> dict[str, list[int]]:
        live: dict[str, list[int]] = defaultdict(list)
        for e in self.events():
            if e["event"] == "accept":
                live[e["id"]].append(e["revision"])
            elif e["event"] == "withdraw":
                live[e["id"]].remove(e["revision"])
        return {k: v for k, v in live.items() if v}

    def record(self, identifier: str, revision: int) -> dict:
        return io.read(self.root / f"manifests/boards/{identifier}_r{revision}.json")

    def boards(self, purpose: str | None = None) -> list[dict]:
        """Current revision of every accepted board, oldest first."""
        rows = [self.record(k, max(v)) for k, v in sorted(self._live().items())]
        return [r for r in rows if purpose is None or r["purpose"] == purpose]

    @property
    def rendered_log(self) -> Path:
        return self.root / "manifests" / "rendered.jsonl"

    def rendered(self, everything=False) -> list[dict]:
        """Drawn boards. A real board of the same position replaces its drawing."""
        if not self.rendered_log.is_file():
            return []
        rows = io.rows(self.rendered_log)
        if everything:
            return rows
        real = {r["position_id"] for r in self.boards()}
        return [r for r in rows if r["position_id"] not in real]

    def _used(self, name: str) -> bool:
        """Files of an interrupted acceptance keep their name forever."""
        return (self.root / f"verified_boards/{name}.png").is_file()

    # Pixels

    def crop(self, row: dict) -> np.ndarray:
        return read_image(self.root / row["board_path"])

    def squares(self, row: dict) -> np.ndarray:
        """RGB (64, 64, 64, 3), the same conversion as in inference."""
        h, w = row["board_size"][::-1]
        return board_squares(self.crop(row), (0, 0, w, h), row["orientation"])

    # Decisions

    def check(
        self,
        image,
        box,
        fen: str,
        orientation: str,
        session: dict,
        *,
        category=None,
        game_id=None,
        replaces=None,
    ) -> tuple[dict, list[str]]:
        """Everything that can be refused, before a single byte is written."""
        board = legal(fen)
        if orientation not in ("white", "black"):
            raise ValueError("Orientation must be white or black")
        x, y, w, h = box = [int(v) for v in box]
        height, width = image.shape[:2]
        if any(overhang(box, width, height)):
            raise ValueError("Board is cut off. Capture it with a small margin")
        if min(w, h) < 8 * SMALL_SQUARE or abs(w - h) > 0.02 * max(w, h):
            raise ValueError("Board box must be square and at least 192 px wide")
        purpose = session["purpose"]
        position = digest(board.board_fen())
        if purpose == "final" and position == START_ID:
            raise ValueError("The start position is reserved for training")
        crop = image[y : y + h, x : x + w].copy()
        cells = px.cut(crop, (0, 0, w, h), orientation)
        marked = px.highlighted(cells)
        category = category or categorize(board, orientation, marked)
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        row = dict(
            purpose=purpose,
            session=session["id"],
            category=category,
            fen=board.fen(),
            placement=board.board_fen(),
            position_id=position,
            game_id=game_id or game_key(board),
            orientation=orientation,
            labels=px.board_labels(board.board_fen(), orientation),
            highlighted=marked,
            box=box,
            board_size=[w, h],
            square_boxes=[list(s.board_box) for s in cells],
            screenshot_size=[width, height],
            theme_id=self.settings.theme_id,
            style_id=self.settings.style_id,
            board_fingerprint=fingerprint(crop),
        )
        notes = []
        for other in self.boards():
            if other["id"] == replaces:
                continue
            if other["board_fingerprint"] == row["board_fingerprint"]:
                raise ValueError(f"Exact duplicate of {other['id']}")
            for key in ("position_id", "game_id"):
                if other[key] == row[key] and other["purpose"] != purpose:
                    raise ValueError(
                        f"{key[:-3].title()} already used for {other['purpose']}: "
                        f"{other['id']}"
                    )
            same = ("position_id", "orientation", "board_size", "highlighted")
            if all(other[k] == row[k] for k in same):
                notes.append(f"Near duplicate of {other['id']}")
        return row, notes

    def accept(
        self,
        image: np.ndarray,
        box,
        fen: str,
        orientation: str,
        session: dict,
        *,
        reviewer: str,
        raw: bytes | None = None,
        category=None,
        game_id=None,
        origin="image",
        flags=None,
        replaces=None,
    ) -> dict:
        """Store one reviewed board, or a new revision of an accepted one."""
        if not reviewer:
            raise ValueError("A board needs a reviewer")
        old = None
        if replaces:
            old = next((r for r in self.boards() if r["id"] == replaces), None)
            if old is None:
                raise ValueError(f"Unknown board: {replaces}")
            if old["purpose"] != session["purpose"]:
                raise ValueError("A correction cannot change the purpose")
        row, notes = self.check(
            image,
            box,
            fen,
            orientation,
            session,
            category=category,
            game_id=game_id,
            replaces=replaces,
        )
        data = encoded(image) if raw is None else raw
        if not np.array_equal(
            cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), image
        ):
            raise ValueError("Original file and reviewed pixels differ")
        self.prepare()
        known = [e for e in self.events() if e["event"] == "accept"]
        if old:
            identifier = replaces
            revision = max(e["revision"] for e in known if e["id"] == replaces) + 1
            while self._used(f"{identifier}_r{revision}"):
                revision += 1
            row["session"] = old["session"]
        else:
            number = len({e["id"] for e in known}) + 1
            while self._used(f"board_{number:04d}_r1"):
                number += 1
            identifier, revision = f"board_{number:04d}", 1
        sha = sha256(data).hexdigest()
        kind = "png" if data.startswith(b"\x89PNG") else "img"
        x, y, w, h = row["box"]
        crop = image[y : y + h, x : x + w].copy()
        name = f"{identifier}_r{revision}"
        row = dict(id=identifier, revision=revision) | row
        row.update(
            raw_path=f"raw_boards/{sha[:24]}.{kind}",
            raw_sha256=sha,
            board_path=f"verified_boards/{name}.png",
            samples_path=f"square_samples/{name}",
            origin=origin,
            status="verified",
            reviewer=reviewer,
            confirmed_warnings=flags or {},
            notes=notes,
            accepted_at=now(),
            chessvision=__version__,
        )
        frozen_write(self.root / row["raw_path"], data)
        frozen_write(self.root / row["board_path"], encoded(crop))
        for s, item in zip(
            px.cut(crop, (0, 0, w, h), orientation), row["labels"], strict=True
        ):
            frozen_write(
                self.root / row["samples_path"] / f"{s.algebraic}_{item}.png",
                encoded(s.image),
            )
        text = json.dumps(row, ensure_ascii=False, indent=2).encode()
        frozen_write(self.root / f"manifests/boards/{name}.json", text)
        # The event comes last. An interrupted write leaves no accepted board.
        self._append(
            event="accept",
            id=identifier,
            revision=revision,
            session=session["id"],
            record_sha256=sha256(text).hexdigest(),
        )
        return row

    def reject(self, session: dict, sha: str, reason="") -> None:
        """Count a refused preview. Its picture is not stored."""
        self._append(event="reject", session=session["id"], sha256=sha, reason=reason)

    def undo(self, session: dict) -> dict | None:
        """Withdraw the newest acceptance of this session."""
        live = self._live()
        for e in reversed(self.events()):
            if (
                e["event"] == "accept"
                and e["session"] == session["id"]
                and e["revision"] in live.get(e["id"], ())
            ):
                self._append(
                    event="withdraw",
                    id=e["id"],
                    revision=e["revision"],
                    session=session["id"],
                )
                return self.record(e["id"], e["revision"])
        return None

    # Integrity

    def validate(self) -> dict:
        """Recompute everything from the stored bytes."""
        problems, conflicts = [], []
        meaning: dict[str, tuple[str, str]] = {}
        accepted = [e for e in self.events() if e["event"] == "accept"]
        for e in accepted:
            name = f"{e['id']}_r{e['revision']}"
            path = self.root / f"manifests/boards/{name}.json"
            if not path.is_file():
                problems.append(f"{name}: record missing")
            elif sha256(path.read_bytes()).hexdigest() != e["record_sha256"]:
                problems.append(f"{name}: record changed")
        if problems:
            return dict(valid=False, boards=0, problems=problems, label_conflicts=[])
        rows = self.boards()
        for row in rows:
            name = f"{row['id']}_r{row['revision']}"
            try:
                raw = (self.root / row["raw_path"]).read_bytes()
                image = read_image(self.root / row["raw_path"])
                x, y, w, h = row["box"]
                crop = image[y : y + h, x : x + w]
                board = legal(row["fen"])
                if sha256(raw).hexdigest() != row["raw_sha256"]:
                    problems.append(f"{name}: original image changed")
                if not np.array_equal(crop, self.crop(row)):
                    problems.append(f"{name}: crop differs from the original")
                if fingerprint(crop.copy()) != row["board_fingerprint"]:
                    problems.append(f"{name}: board fingerprint differs")
                if (
                    px.board_labels(board.board_fen(), row["orientation"])
                    != row["labels"]
                ):
                    problems.append(f"{name}: labels do not follow the FEN")
                for s, item in zip(
                    px.cut(self.crop(row), (0, 0, w, h), row["orientation"]),
                    row["labels"],
                    strict=True,
                ):
                    file = self.root / row["samples_path"] / f"{s.algebraic}_{item}.png"
                    if not np.array_equal(read_image(file), s.image):
                        problems.append(f"{name}: square {s.algebraic} differs")
                for pixels, item in zip(self.squares(row), row["labels"], strict=True):
                    key = fingerprint(pixels)
                    first = meaning.setdefault(key, (item, name))
                    if first[0] != item:
                        conflicts.append([first[1], first[0], name, item])
            except (OSError, ValueError) as exc:
                problems.append(f"{name}: {exc}")
        for row in self.rendered():
            path = self.root / row["board_path"]
            if (
                not path.is_file()
                or sha256(path.read_bytes()).hexdigest() != row["raw_sha256"]
            ):
                problems.append(f"{row['id']}: drawn board changed")
        for key in ("position_id", "game_id"):
            sides = defaultdict(set)
            for row in rows:
                sides[row[key]].add(row["purpose"])
            problems += [
                f"{key} {v} is in training and final"
                for v, found in sides.items()
                if len(found) > 1
            ]
        return dict(
            valid=not problems and not conflicts,
            boards=len(rows),
            problems=problems,
            label_conflicts=conflicts,
        )
