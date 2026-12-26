"""Draw the tracking pages. Reads snapshots only and changes nothing.

Every page function returns clickable areas as (box, action). An action is a
plain tuple such as ("row", 3), which the panel translates into a command.
"""

from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

import chess
import cv2
import numpy as np

from chessvision.detection.models import Box
from chessvision.evaluation.board_view import square_at
from chessvision.live.explain import objections
from chessvision.live.models import State
from chessvision.live.view import (
    AMBER,
    BLUE,
    RED,
    WIDTH,
    _centered,
    _panel,
    around,
    board_picture,
    corners,
    fit,
)
from chessvision.visualization.render import INK, MINT, MUTED, WHITE, label

from .board_converter import to_ids, to_placement
from .events import ERRORS, Decision
from .fen_manager import FIELDS, possible_en_passant
from .game_state import ASSISTED, IMPORTED, RECOVERED
from .tracker import Snapshot, Sync, Tracking

type Hits = list[tuple[Box, tuple]]

PAGES = ("Recognition", "Tracking", "Inspector", "Keys", "Sessions")
SMALL: Box = (16, 92, 286, 286)
SEEN: Box = (16, 412, 280, 280)
MAIN: Box = (322, 92, 480, 480)
MOVES: Box = (822, 92, 290, 480)
FEN: Box = (322, 604, 790, 88)
SIDE: Box = (1130, 92, 334, 600)
LINE = 20
VIOLET = (240, 150, 200)  # Moves read with doubts, see game_state.ASSISTED.
COLORS = {
    Tracking.TRACKING: MINT,
    Tracking.MOVE_DETECTED: MINT,
    Tracking.GAME_OVER: MINT,
    Tracking.POSITION_RECOGNIZED: BLUE,
    Tracking.WAITING_FOR_STABILITY: BLUE,
    Tracking.RECOVERING: AMBER,
    Tracking.AMBIGUOUS: AMBER,
    Tracking.BOARD_LOST: RED,
    Tracking.DESYNCHRONIZED: RED,
}
MEANING = {
    Tracking.UNINITIALIZED: "No game and no board yet.",
    Tracking.WAITING_FOR_BOARD: "Looking for a chessboard.",
    Tracking.WAITING_FOR_STABILITY: "Waiting for a settled board.",
    Tracking.POSITION_RECOGNIZED: "Board read. Press W to start a game.",
    Tracking.TRACKING: "The game fits the board.",
    Tracking.MOVE_DETECTED: "A legal move was found.",
    Tracking.AMBIGUOUS: "Several legal explanations.",
    Tracking.RECOVERING: "Board not explained yet.",
    Tracking.DESYNCHRONIZED: "Game and board do not fit. Y starts again here.",
    Tracking.BOARD_LOST: "Board not visible. The game is kept.",
    Tracking.GAME_OVER: "The game has ended.",
    Tracking.PAUSED: "Capture is off. The game is kept.",
}
HELP = (
    (
        "TRACKING",
        (
            ("W", "new game from the board on screen"),
            ("I", "import a FEN or a PGN"),
            ("U", "copy the FEN"),
            ("E", "export the game as PGN"),
            ("Y", "accept the seen board as a new start"),
            ("J, ENTER", "choose between several explanations"),
            (", and .", "look back and forward through the moves"),
            ("A", "save the session"),
            ("0 0", "reset tracking, the old session is saved"),
        ),
    ),
    (
        "PAGES",
        (
            ("1", "recognition"),
            ("2", "tracking"),
            ("3", "inspector"),
            ("4", "this list"),
            ("5", "sessions and errors"),
            ("TAB", "next page"),
        ),
    ),
    (
        "CAPTURE",
        (
            ("SPACE", "start or pause"),
            ("R", "select the board area"),
            ("F", "use the full monitor"),
            ("N", "next monitor"),
            ("O", "turn the board, never a move"),
            ("D", "automatic board detection"),
            ("T", "read the board again"),
            ("M", "next backend"),
            ("S", "save a diagnosis locally"),
            ("Q Q", "close, ESC ESC works too"),
        ),
    ),
    (
        "RECOGNITION PAGE",
        (
            ("G", "grid"),
            ("K", "coordinates"),
            ("L", "piece labels"),
            ("C", "scores"),
            ("X", "changed squares"),
            ("B", "reconstructed board"),
            ("H", "diagnostics"),
            ("Z", "zoom to the board"),
            ("V", "clean view"),
            ("P", "square inspection"),
        ),
    ),
)
TRACK_KEYS = (
    ("SPACE", "start / pause"),
    ("W", "new game"),
    ("I", "import"),
    ("U", "copy FEN"),
    ("E", "export PGN"),
    ("Y", "accept board"),
    ("J ENTER", "choose"),
    (",  .", "look back"),
    ("A", "save"),
    ("0 0", "reset"),
    ("O", "turn board"),
    ("4", "all keys"),
)


@dataclass
class Ui:
    """What the user looks at. It never influences the game."""

    page: int = 0
    review: int | None = None  # Index in rows, -1 is the start, None follows.
    option: int = 0
    decision: int | None = None  # None follows the newest.
    sessions: list = field(default_factory=list)  # (path, text)


def wrap(text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line] if line else lines


def moment(time: float) -> str:
    """Clock time of live readings, seconds in recorded stories."""
    if time > 1e9:
        return datetime.fromtimestamp(time).strftime("%H:%M:%S")
    return f"{time:.1f} s"


@lru_cache(maxsize=2)
def _spots(orientation: str) -> dict[str, tuple[int, int]]:
    return {
        chess.square_name(square_at(i, orientation)): divmod(i, 8) for i in range(64)
    }


def draw_board(
    canvas, area: Box, placement: str | None, orientation: str, last=(), marks=()
) -> None:
    """last is filled softly, marks get corners."""
    x, y, size, _ = area
    if placement is None:
        _centered(canvas, area, "No board")
        return
    image = board_picture(to_ids(placement, orientation), orientation, size)
    unit, spots = size / 8, _spots(orientation)

    def box(name):
        row, col = spots[name]
        return (
            (round(col * unit), round(row * unit)),
            (round((col + 1) * unit) - 1, round((row + 1) * unit) - 1),
        )

    for name in last:
        (a, b), (c, d) = box(name)
        part = image[b : d + 1, a : c + 1]
        part[:] = (0.62 * part + 0.38 * np.array((40, 210, 250))).astype(np.uint8)
    for name in marks:
        corners(image, *box(name), RED, 3)
    if size >= 280:
        for name, (row, col) in spots.items():
            (a, b), (_, d) = box(name)
            if row == 7:
                label(image, name[0], a + 3, d - 3, 0.34, INK)
            if col == 0:
                label(image, name[1], a + 3, b + 12, 0.34, INK)
    canvas[y : y + size, x : x + size] = image


def draw_tabs(canvas, page: int, snap: Snapshot, pages=PAGES) -> Hits:
    """The page row, with the tracking state visible on every page."""
    x, y, hits = 16, 46, []
    size = 132 if len(pages) <= 5 else 120
    for n, title in enumerate(pages):
        box = x, y, size, 22
        active = n == page
        cv2.rectangle(
            canvas, (x, y), (x + size - 1, y + 21),
            MINT if active else (70, 58, 45), -1,
        )  # fmt: skip
        label(
            canvas, f"{n + 1}  {title}", x + 8, y + 16, 0.44, INK if active else WHITE
        )
        hits.append((box, ("page", n)))
        x += size + 6
    text = f"Tracking: {snap.state.value}"
    if snap.event and snap.node:
        text += f"   {snap.event.kind.value}: {snap.event.text}"
    label(
        canvas,
        text[: 84 if size > 120 else 66],
        x + 10,
        y + 16,
        0.44,
        COLORS.get(snap.state, MUTED),
    )
    return hits


def _rows(canvas, x, y, title, rows) -> int:
    label(canvas, title, x, y, 0.4, MINT)
    for name, value, *color in rows:
        y += 17
        label(canvas, name, x, y, 0.4, MUTED)
        label(canvas, value, x + 128, y, 0.41, color[0] if color else WHITE)
    return y + 23


def _chips(canvas, x, y, title, choices) -> tuple[int, Hits]:
    """Small buttons to supply a field that no picture can show."""
    label(canvas, title, x, y + 14, 0.39, AMBER)
    hits, at = [], x + 88
    for text, action in choices:
        width = 12 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        if at + width > x + 312:
            at, y = x + 88, y + 23
        cv2.rectangle(canvas, (at, y), (at + width, y + 19), (90, 74, 56), -1)
        label(canvas, text, at + 6, y + 14, 0.4, WHITE)
        hits.append(((at, y, width + 1, 20), action))
        at += width + 6
    return y + 24, hits


def gaps(snap: Snapshot) -> list[tuple[str, list[tuple[str, tuple]]]]:
    """Unknown fields of a start position with the values that are possible."""
    node = snap.node
    if node is None or node.parent is not None or snap.rows:
        return []
    position, out = node.position, []
    unknown = position.unknown
    if "turn" in unknown:
        out.append(
            (
                "To move?",
                [
                    ("white", ("supply", "turn", "w")),
                    ("black", ("supply", "turn", "b")),
                ],
            )
        )
    if "castling" in unknown:
        rights = position.assumed
        texts = [rights, "-"]
        if len(rights) > 1:
            texts[1:1] = list(rights)
        out.append(("Castling?", [(t, ("supply", "castling", t)) for t in texts]))
    if "en_passant" in unknown and "turn" not in unknown:
        targets = [chess.square_name(s) for s in possible_en_passant(position.board())]
        choices = [(t, ("supply", "en_passant", t)) for t in ["-", *targets]]
        out.append(("En passant?", choices))
    if {"halfmove", "fullmove"} & unknown:
        out.append(("Counters?", [("0 and 1", ("counters",))]))
    return out


def reading(view, orientation: str) -> tuple[str | None, tuple[str, ...], str]:
    """The unconfirmed board on screen, its doubtful squares, and the reason."""
    state = view.state if view else None
    if state is None or state.raw is None or state.state is State.STABLE:
        return None, (), ""
    placement = to_placement(state.raw, orientation)
    doubts = tuple(s.square for s in state.uncertain)
    return placement, doubts, ". ".join(objections(state))


def verdict(outcome: str) -> tuple[str, str, str]:
    """'1-0 checkmate' as ('CHECKMATE', 'White wins', 'Result: 1-0')."""
    result, _, how = outcome.partition(" ")
    winner = {"1-0": "White wins", "0-1": "Black wins"}.get(result, "Draw")
    return how.upper(), winner, f"Result: {result}"


def draw_result(canvas, area: Box, outcome: str, final: str) -> None:
    x, y, w, h = area
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (70, 58, 45), -1)
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), MINT, 2)
    title, winner, result = verdict(outcome)
    size = 0.75 if len(title) < 14 else 0.45
    label(canvas, title, x + 14, y + 28, size, MINT, 2)
    label(canvas, winner, x + 14, y + 52, 0.55, WHITE)
    label(canvas, result, x + 14, y + 73, 0.45, WHITE)
    if final:
        label(canvas, f"Final move: {final}", x + 14, y + 92, 0.45, WHITE)


def draw_side(canvas, snap: Snapshot, stats: dict, dropped: int, why="") -> Hits:
    _panel(canvas, SIDE, "GAME")
    x, y = SIDE[0] + 12, SIDE[1] + 24
    label(canvas, snap.state.value, x, y, 0.6, COLORS.get(snap.state, MUTED), 2)
    text = snap.hint or MEANING[snap.state]
    if why and snap.state is not Tracking.GAME_OVER:
        text = f"{why}. {snap.assist}" if snap.assist else f"{why}."
    for line in wrap(text, 45)[:3]:
        y += 17
        label(canvas, line, x, y, 0.4, WHITE)
    y, hits = SIDE[1] + 92, []
    position = snap.position
    if position:
        record = snap.node.record

        def known(name):
            value = position.field(name)
            return ("unknown", AMBER) if value is None else (value, WHITE)

        last = "-"
        if record:
            last = f"{record.san}   ({record.uci})"
        check = "-" if snap.turn is None else "CHECK" if snap.check else "no"
        y = _rows(
            canvas, x, y, "POSITION",
            (
                ("Side to move", *(
                    (snap.turn, WHITE) if snap.turn else ("unknown", AMBER)
                )),
                ("Last move", last),
                ("Check", check, RED if snap.check else WHITE),
                ("Result", snap.outcome or "-", MINT),
                ("Castling rights", *known("castling")),
                ("En passant", *known("en_passant")),
                ("Move number", *known("fullmove")),
                ("Halfmove clock", *known("halfmove")),
            ),
        )  # fmt: skip
        missing = gaps(snap)
        if missing:
            label(canvas, "NOT VISIBLE IN A PICTURE, CLICK TO SET", x, y, 0.4, AMBER)
            y += 6
            for title, choices in missing:
                y, more = _chips(canvas, x, y, title, choices)
                hits += more
            y += 18
    median, p95 = stats["median_ms"], stats["p95_ms"]

    def ms(name):
        if name not in median:
            return "-"
        return f"{median[name]:.2f} ms (p95 {p95[name]:.2f})"

    score = "-" if snap.confidence is None else f"{snap.confidence:.4f} lowest square"
    y = _rows(
        canvas, x, y, "AGREEMENT",
        (
            ("Vision", snap.visual),
            ("Game and board", snap.sync.value,
             MINT if snap.sync is Sync.SYNCED else AMBER),
            ("Score", score),
            ("Move check", ms("validation")),
            ("Recovery", ms("recovery")),
            ("Tracking delay", ms("queue to result")),
        ),
    )  # fmt: skip
    c = snap.counts
    if y + 7 * 17 < SIDE[1] + SIDE[3]:
        _rows(
            canvas, x, y, "SESSION",
            (
                ("Games, branches", f"{snap.games}, {snap.variations}"),
                ("Moves seen", str(c.get("move", 0))),
                (
                    "Assisted, recovered",
                    f"{c.get('assisted move', 0)}, {c.get('recovered move', 0)}",
                ),
                ("Back, jumps", f"{c.get('undo', 0)}, {c.get('jump', 0)}"),
                ("Refused boards", str(c.get("rejected", 0))),
                ("Lost agreement", f"{c.get('desynchronized', 0)}, dropped {dropped}"),
            ),
        )  # fmt: skip
    return hits


def draw_moves(canvas, snap: Snapshot, ui: Ui) -> Hits:
    """Score sheet, or the list of explanations when a choice is needed."""
    x, y, w, h = MOVES
    if snap.options:
        _panel(canvas, MOVES, "WHICH ONE HAPPENED?   J, then ENTER")
        hits = []
        for n, option in enumerate(snap.options):
            top = y + 12 + 36 * n
            chosen = n == ui.option % len(snap.options)
            cv2.rectangle(
                canvas, (x + 8, top), (x + w - 9, top + 30),
                AMBER if chosen else (90, 74, 56), 2 if chosen else -1,
            )  # fmt: skip
            label(canvas, f"{n + 1}.  {option.text}"[:34], x + 18, top + 20, 0.45)
            hits.append(((x + 8, top, w - 16, 31), ("option", n)))
        return hits
    _panel(canvas, MOVES, "MOVES")
    if snap.node is None:
        _centered(canvas, MOVES, "No game. W starts one.", 0, 0.5)
        return []
    places, line = [], -1
    for row in snap.rows:
        black = row.label.endswith("...")
        if not black or line < 0:
            line += 1
        places.append((line, black))
    here = next(
        (i for i, r in enumerate(snap.rows) if r.node == snap.node.id), -1
    )  # -1 is the start.
    if snap.outcome:
        h -= 108
        final = snap.rows[here].san if here >= 0 else ""
        draw_result(canvas, (x + 8, y + h, w - 16, 100), snap.outcome, final)
    chosen = here if ui.review is None else ui.review
    room = (h - 52) // LINE
    focus = places[chosen][0] if chosen >= 0 else 0
    first = max(0, min(focus - room // 2, line + 1 - room))
    hits = [((x + 8, y + 4, w - 16, 18), ("row", -1))]
    color = MINT if chosen < 0 else MUTED
    label(canvas, "start" + ("  <" if here < 0 else ""), x + 14, y + 18, 0.4, color)
    for i, (row, (at, black)) in enumerate(zip(snap.rows, places, strict=True)):
        if not first <= at < first + room:
            continue
        top = y + 24 + (at - first) * LINE
        if not black or i == 0:
            label(canvas, row.label.rstrip(".") + ".", x + 14, top + 15, 0.42, MUTED)
        left = x + (166 if black else 62)
        if i == chosen:
            cv2.rectangle(
                canvas, (left - 5, top), (left + 92, top + LINE - 1), (95, 110, 50), -1
            )
        color = WHITE
        if row.origin == RECOVERED:
            color = AMBER
        elif row.origin == ASSISTED:
            color = VIOLET
        elif row.origin == IMPORTED:
            color = BLUE
        if row.future:
            color = tuple(int(0.55 * c) for c in color)
        label(
            canvas, row.san + (" <" if i == here else ""), left, top + 15, 0.46, color
        )
        hits.append(((left - 5, top, 98, LINE), ("row", i)))
    y += h - 8
    for text, color, at in (
        ("seen", WHITE, 12), ("assisted", VIOLET, 48), ("recovered", AMBER, 106),
        ("imported", BLUE, 172), ("< now", MUTED, 234),
    ):  # fmt: skip
        label(canvas, text, x + at, y, 0.38, color)
    return hits


def draw_fen(canvas, snap: Snapshot) -> None:
    x, y, w, h = FEN
    _panel(canvas, FEN, "FEN   (U copies it)")
    position = snap.position
    if position is None:
        seen = snap.seen or "-"
        label(canvas, "Seen pieces only", x + 12, y + 22, 0.42, MUTED)
        label(canvas, seen, x + 12, y + 44, 0.45, WHITE)
        label(
            canvas, "A complete FEN needs a started game.", x + 12, y + 68, 0.4, MUTED
        )
        return
    label(canvas, "Pieces", x + 12, y + 22, 0.42, MUTED)
    label(canvas, position.placement, x + 90, y + 22, 0.45, WHITE)
    good = position.complete
    label(canvas, "Complete" if good else "Partial", x + 12, y + 46, 0.42, MUTED)
    label(canvas, position.describe(), x + 90, y + 46, 0.45, MINT if good else AMBER)
    if good:
        text = "Follows from the start (seen or given by you) and the legal moves."
    else:
        names = ", ".join(f.replace("_", " ") for f in FIELDS if f in position.unknown)
        text = f"NOT COMPLETE. Unknown (?): {names}"
    label(canvas, text, x + 12, y + 72, 0.4, MUTED if good else AMBER)


def page_tracking(canvas, view, snap, ui: Ui, orientation, stats, dropped=0) -> Hits:
    """view is the live view of the recognizer, None in the playback tool."""
    _panel(canvas, SMALL, "LIVE INPUT")
    frame = view.frame if view else None
    if frame is None:
        _centered(canvas, SMALL, "Press SPACE to start", 0, 0.5, WHITE)
    else:
        box = view.state.box
        current = view.running and box is not None and view.state.epoch == frame.epoch
        part = around(box, frame.image.shape) if current else None
        if part and min(part[2:]) < 1:
            part = None
        small, at = fit(frame.image, SMALL, part)
        if not view.running:
            small = (small * 0.45).astype(np.uint8)
        canvas[at.y : at.y + at.h, at.x : at.x + at.w] = small
        if not view.running:
            _centered(canvas, SMALL, "PAUSED", 0, 0.7, WHITE)
    differs = snap.differs if snap.node else ()
    raw, doubts, why = reading(view, orientation)
    if raw:
        _panel(canvas, SEEN, "RAW READING, NOT CONFIRMED")
        draw_board(canvas, SEEN, raw, orientation, marks=doubts)
    else:
        title = f"SEEN BOARD   {len(differs)} squares differ" if differs else ""
        _panel(canvas, SEEN, title or "SEEN BOARD")
        draw_board(canvas, SEEN, snap.seen, orientation, marks=differs)

    node = snap.node
    placement = node.position.placement if node else None
    record = node.record if node else None
    last = (record.source, record.target) if record else ()
    title = "LAST VALIDATED BOARD"
    if ui.review is not None and ui.review < len(snap.rows):
        row = snap.rows[ui.review] if ui.review >= 0 else None
        placement = row.placement if row else snap.root
        last = row.squares if row else ()
        name = f"{row.label} {row.san}" if row else "start"
        title = f"LOOKING BACK AT {name}   (the game itself does not move)"
    _panel(canvas, MAIN, title)
    if placement is None:
        _centered(canvas, MAIN, "No game yet", -12, 0.8, WHITE)
        _centered(canvas, MAIN, "SPACE reads the board, W starts a game from it.", 20)
    else:
        draw_board(canvas, MAIN, placement, orientation, last)
        x, y, w, h = MAIN
        color = COLORS.get(snap.state, MUTED) if ui.review is None else BLUE
        cv2.rectangle(canvas, (x - 3, y - 3), (x + w + 2, y + h + 2), color, 3)
    hits = draw_moves(canvas, snap, ui)
    draw_fen(canvas, snap)
    return hits + draw_side(canvas, snap, stats, dropped, why)


def page_inspector(canvas, snap: Snapshot, ui: Ui, orientation: str) -> Hits:
    """Everything that led to one decision."""
    left, right = (16, 92, 400, 400), (432, 92, 400, 400)
    text, info = (16, 524, 816, 168), (848, 92, 616, 600)
    total = len(snap.decisions)
    if not total:
        _panel(canvas, info, "INSPECTOR")
        _centered(canvas, info, "No decision yet. It fills with the first board.")
        return []
    n = total - 1 if ui.decision is None else max(0, min(ui.decision, total - 1))
    d: Decision = snap.decisions[n]
    move = ()
    if d.accepted:
        move = d.accepted[-1][:2], d.accepted[-1][2:4]
    _panel(canvas, left, "BEFORE")
    draw_board(canvas, left, d.before.split()[0] if d.before else None, orientation)
    _panel(canvas, right, "SEEN   (red corners: changed squares)")
    draw_board(
        canvas, right, d.observation.placement, orientation, move, marks=d.changed
    )
    _panel(canvas, text, f"DECISION {n + 1} OF {total}   (, and . browse)")
    x, y = text[0] + 12, text[1] + 22
    color = {"accepted": MINT, "unchanged": MINT, "recognized": BLUE}.get(
        d.result, AMBER if d.result == "ambiguous" else RED
    )
    label(canvas, d.result.upper(), x, y, 0.55, color, 2)
    label(
        canvas,
        f"found by: {d.stage}     game and board: {d.state}     "
        f"{moment(d.observation.time)}, frame {d.observation.id}",
        x + 160, y, 0.42, MUTED,
    )  # fmt: skip
    lines = [("Why", d.reason)]
    lines.append(("Changed", " ".join(d.changed) or "nothing"))
    lines.append(("Accepted", " ".join(d.accepted) or "no new move"))
    if d.options:
        lines.append(("Possible", " | ".join(o.text for o in d.options)))
    if d.also:
        lines.append(("Weaker", " | ".join(d.also)))
    lines.append(("FEN after", d.fen_after or "unchanged"))
    lines.append(("Work", f"{d.tried} moves applied, {d.milliseconds:.2f} ms"))
    for name, value in lines[:7]:
        y += 20
        label(canvas, name, x, y, 0.42, MUTED)
        label(canvas, value[:98], x + 84, y, 0.42, WHITE)
    fits = [c for c in d.candidates if c.fits]
    rest = [c for c in d.candidates if not c.fits]
    _panel(
        canvas, info,
        f"LEGAL MOVES OF THE LAST POSITION   {len(fits)} fit, {len(rest)} rejected",
    )  # fmt: skip
    x, y = info[0] + 12, info[1] + 22
    if not d.candidates:
        note = "The pieces are the same, so no move was tried."
        if d.result != "unchanged":
            note = "No move was tried. " + d.reason
        label(canvas, note[:78], x, y, 0.42, MUTED)
    for i, c in enumerate([*fits, *rest][:56]):
        col, row = divmod(i, 28)
        u, v = x + 298 * col, y + 20 * row
        label(canvas, c.uci, u, v, 0.42, MINT if c.fits else WHITE)
        reason = "fits exactly" if c.fits else c.reason
        reason = reason if len(reason) <= 31 else reason[:29] + ".."
        label(canvas, reason, u + 52, v, 0.38, MINT if c.fits else MUTED)
    if len(d.candidates) > 56:
        more = f"and {len(d.candidates) - 56} more"
        label(canvas, more, x, info[1] + info[3] - 8, 0.38, MUTED)
    return []


def page_keys(canvas, engine=()) -> Hits:
    """engine adds the keys of the engine pages, if there are any."""
    x = 16
    for title, rows in HELP:
        _panel(canvas, (x, 92, 354, 600), title)
        for n, (key, text) in enumerate(rows):
            label(canvas, key, x + 12, 122 + 30 * n, 0.46, MINT)
            label(canvas, text, x + 88, 122 + 30 * n, 0.4, WHITE)
        x += 365
    if engine:
        label(canvas, "6 7", 393, 302, 0.46, MINT)
        label(canvas, "engine analysis, diagnostics", 469, 302, 0.4, WHITE)
        label(canvas, "ON THE ENGINE PAGES", 393, 344, 0.45, MUTED)
        for n, (key, text) in enumerate(engine):
            label(canvas, key, 393, 372 + 27 * n, 0.46, MINT)
            label(canvas, text, 469, 372 + 27 * n, 0.4, WHITE)
    note = (
        "A picture shows only the pieces. Whose turn it is, castling, en passant "
        "and the counters come from the start position and the moves."
    )
    for n, line in enumerate(wrap(note, 42)):
        label(canvas, line, 28, 430 + 20 * n, 0.42, MUTED)
    return []


def page_sessions(canvas, snap: Snapshot, ui: Ui) -> Hits:
    left, right = (16, 92, 716, 600), (748, 92, 716, 600)
    _panel(canvas, left, "SAVED SESSIONS   click one to load it, A saves this one")
    hits = []
    for n, (_, text) in enumerate(ui.sessions[:20]):
        top = left[1] + 10 + 28 * n
        cv2.rectangle(canvas, (26, top), (720, top + 23), (70, 58, 45), -1)
        label(canvas, text, 36, top + 16, 0.44)
        hits.append(((26, top, 695, 24), ("session", n)))
    if not ui.sessions:
        _centered(canvas, left, "Nothing saved yet")
    errors = [e for e in snap.events if e.kind in ERRORS][-27:]
    _panel(canvas, right, "WHERE GAME AND BOARD DID NOT FIT")
    for n, e in enumerate(reversed(errors)):
        y = right[1] + 24 + 21 * n
        label(canvas, moment(e.time), right[0] + 12, y, 0.4, MUTED)
        label(canvas, e.kind.value, right[0] + 90, y, 0.4, AMBER)
        label(canvas, e.text[:66], right[0] + 200, y, 0.4, WHITE)
    if not errors:
        _centered(canvas, right, "No errors in this session")
    return hits


def draw_track_keys(canvas) -> None:
    x, step = 16, (WIDTH - 32) // len(TRACK_KEYS)
    for key, text in TRACK_KEYS:
        label(canvas, key, x, 786, 0.46, MINT)
        label(canvas, text, x, 804, 0.4, MUTED)
        x += step


def inside(hits: Hits, x: int, y: int) -> tuple | None:
    for (left, top, w, h), action in hits:
        if left <= x < left + w and top <= y < top + h:
            return action
    return None
