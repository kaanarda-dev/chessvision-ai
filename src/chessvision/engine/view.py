"""Draw the engine pages. Reads snapshots only and changes nothing."""

from dataclasses import dataclass, field
from datetime import datetime

import chess
import cv2

from chessvision.detection.models import Box
from chessvision.live.view import AMBER, BLUE, RED, WIDTH, _centered, _panel, corners
from chessvision.tracking.tracker import Snapshot
from chessvision.tracking.view import Hits, _spots, draw_board, wrap
from chessvision.visualization.render import INK, MINT, MUTED, WHITE, label

from .analysis_result import AnalysisResult
from .analysis_service import Status
from .engine_config import CUSTOM, SearchLimits
from .engine_events import MEANING, EngineState
from .evaluation import Score
from .position import AnalysisPosition, Ending, ending
from .principal_variation import Candidate

FONT = cv2.FONT_HERSHEY_SIMPLEX
BUTTON, LIT, CARD = (90, 74, 56), (110, 125, 60), (62, 50, 38)
COLORS = {
    EngineState.READY: MINT,
    EngineState.COMPLETED: MINT,
    EngineState.ANALYZING: BLUE,
    EngineState.INITIALIZING: BLUE,
    EngineState.WAITING_FOR_POSITION: AMBER,
    EngineState.RESTARTING: AMBER,
    EngineState.CANCELLED: AMBER,
    EngineState.NOT_INSTALLED: RED,
    EngineState.ERROR: RED,
}
KEYS = (
    ("G", "start / stop"),
    ("P", "preset"),
    ("-  +", "depth"),
    ("L", "lines"),
    ("V", "next line"),
    ("Z  X", "step line"),
    (",  .", "game moves"),
    ("B", "source"),
    ("I", "import"),
    ("K", "copy move"),
    ("C", "copy all"),
    ("H", "layout"),
    ("8", "clear cache"),
    ("9", "restart"),
)
HELP = (
    ("G", "start or stop the analysis"),
    ("P", "next preset"),
    ("- +", "smaller or larger depth"),
    ("L", "number of candidate lines"),
    ("V", "select the next line"),
    ("Z X", "step back and forward in the line"),
    (", .", "earlier and later game moves"),
    ("B", "tracked game or imported position"),
    ("I U", "import FEN or PGN, copy the FEN"),
    ("K C", "copy the best move, copy everything"),
    ("H", "compact or expanded layout"),
    ("8 9", "clear the cache, restart the engine"),
)


@dataclass(frozen=True)
class Layout:
    bar: Box
    board: Box
    right: Box
    chips: Box
    left: Box | None


EXPANDED = Layout(
    (290, 92, 24, 512), (324, 92, 512, 512), (854, 92, 610, 600),
    (290, 618, 546, 74), (16, 92, 256, 600),
)  # fmt: skip
COMPACT = Layout(
    (16, 92, 24, 600), (50, 92, 600, 600), (668, 92, 796, 512),
    (668, 618, 796, 74), None,
)  # fmt: skip


@dataclass
class EngineUi:
    """What the user looks at. It never influences the game."""

    running: bool = False  # The user has switched the analysis on.
    confirmed: bool = False  # Not a game in progress, said once per start.
    imported: AnalysisPosition | None = None
    cursor: int = 0  # Moves of the imported game that are played.
    use_import: bool = False
    line: int = 0
    ply: int = 0  # Steps into the line, 0 shows the position itself.
    frozen: Candidate | None = None  # The line being stepped through.
    compact: bool = False
    bar: float = 0.5
    limits: SearchLimits = field(default_factory=SearchLimits)


@dataclass(frozen=True)
class Scene:
    """Everything one picture of the page needs."""

    snap: Snapshot
    ui: EngineUi
    status: Status
    position: AnalysisPosition | None
    result: AnalysisResult | None  # Only if it belongs to position.
    reason: str  # Why there is no analysis, or empty.
    placement: str | None
    last: tuple[str, ...]
    orientation: str
    cache: tuple[int, int, int, float | None]  # size, hits, misses, rate
    reading: tuple = (None, (), "")  # Unconfirmed board, doubts, reason.


def width(text: str, size: float) -> int:
    return cv2.getTextSize(text, FONT, size, 1)[0][0]


def clip(text: str, size: float, room: int) -> str:
    """Shorten with two dots instead of leaving the panel."""
    if width(text, size) <= room:
        return text
    while text and width(text + "..", size) > room:
        text = text[:-1]
    return text + ".."


def flow(words: list[str], size: float, room: int, rows: int) -> list[str]:
    """Fill rows with whole words. The last row ends with .. if more follows."""
    lines, line = [], ""
    for n, word in enumerate(words):
        longer = f"{line} {word}".strip()
        if width(longer, size) <= room:
            line = longer
            continue
        if len(lines) == rows - 1:
            return [*lines, clip(" ".join([line, *words[n:]]), size, room)]
        lines.append(line)
        line = word
    return [*lines, line]


def count(number: int) -> str:
    for size, unit in ((10**9, "G"), (10**6, "M"), (10**3, "k")):
        if number >= size:
            return f"{number / size:.1f}{unit}"
    return str(number)


def draw_bar(canvas, area: Box, share: float, score: Score | None, bottom: str) -> None:
    """White's part grows from White's side of the board."""
    x, y, w, h = area
    if score is None:
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), BUTTON, -1)
        for top in range(y + 6, y + h - 8, 16):  # Hatched: no value, not equal.
            cv2.line(canvas, (x + 3, top + 8), (x + w - 4, top), MUTED, 1)
        label(canvas, "n/a", x, y + h + 13, 0.36, MUTED)
        return
    white = round(share * h)
    light, dark = (235, 235, 235), (45, 40, 36)
    split = y + h - white if bottom == "white" else y + white
    first, second = (dark, light) if bottom == "white" else (light, dark)
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), second, -1)
    if split > y:
        cv2.rectangle(canvas, (x, y), (x + w - 1, split - 1), first, -1)
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), MUTED, 1)
    middle = y + h // 2
    cv2.line(canvas, (x - 3, middle), (x + w + 2, middle), AMBER, 1)
    text = score.text().replace("1/2-1/2", "1/2")
    # On the side of the player who is ahead, inside the bar.
    ahead_is_low = (score.value >= 0) == (bottom == "white")
    color = dark if score.value >= 0 else light
    size = 0.36 if width(text, 0.36) <= w else 0.29
    at = x + max(0, (w - width(text, size)) // 2)
    label(canvas, text, at, y + h - 6 if ahead_is_low else y + 13, size, color)


def _box(area: Box, name: str, orientation: str):
    x, y, size, _ = area
    row, col = _spots(orientation)[name]
    unit = size / 8
    return (
        (x + round(col * unit) + 2, y + round(row * unit) + 2),
        (x + round((col + 1) * unit) - 3, y + round((row + 1) * unit) - 3),
    )


def draw_candidate(canvas, area: Box, board: chess.Board, line, color, orientation):
    """Mark the move of a line: thick target, thin source, words for the rest."""
    move = chess.Move.from_uci(line.move)
    cv2.rectangle(canvas, *_box(area, line.source, orientation), color, 2)
    cv2.rectangle(canvas, *_box(area, line.target, orientation), color, 4)
    note = f"={line.promotion.upper()}" if line.promotion else ""
    if board.is_castling(move):
        note, short = "castle", board.is_kingside_castling(move)
        rank = line.source[1]
        for name in (
            f"{'h' if short else 'a'}{rank}",
            f"{'f' if short else 'd'}{rank}",
        ):
            corners(canvas, *_box(area, name, orientation), color, 3)
    elif board.is_en_passant(move):
        note = "e.p."
        corners(
            canvas, *_box(area, line.target[0] + line.source[1], orientation), color, 3
        )
    if note:
        (left, top), _ = _box(area, line.target, orientation)
        size = width(note, 0.45) + 8
        cv2.rectangle(canvas, (left, top), (left + size, top + 18), color, -1)
        label(canvas, note, left + 4, top + 14, 0.45, INK)


def chips(canvas, area: Box, rows) -> Hits:
    """Rows of buttons. Every button also has a key or a number to enter."""
    hits, (x, y, w, _) = [], area
    for texts in rows:
        at = x
        for text, action, lit in texts:
            size = width(text, 0.4) + 12
            if at + size > x + w:
                break
            cv2.rectangle(
                canvas, (at, y), (at + size, y + 20), LIT if lit else BUTTON, -1
            )
            label(canvas, text, at + 6, y + 14, 0.4, WHITE)
            hits.append(((at, y, size + 1, 21), action))
            at += size + 6
        y += 26
    return hits


def draw_left(canvas, area: Box, scene: Scene) -> None:
    x, y, w, _ = area
    snap, ui = scene.snap, scene.ui
    small = x, y, w, w
    if ui.use_import:
        _panel(canvas, small, "SOURCE: IMPORTED")
        final = ui.imported
        board = final.board().board_fen() if final else None
        draw_board(canvas, small, board, scene.orientation)
        moves = len(final.moves) if final else 0
        names = ("Import", f"game, {moves} moves" if moves else "one position")
    else:
        raw, doubts, _ = scene.reading
        if raw:
            _panel(canvas, small, "RAW READING, NOT CONFIRMED")
            draw_board(canvas, small, raw, scene.orientation, marks=doubts)
        else:
            _panel(canvas, small, "LAST VALIDATED BOARD")
            draw_board(canvas, small, snap.seen, scene.orientation, marks=snap.differs)
        names = ("Tracking", snap.state.value)
    top = y + w + 28
    _panel(canvas, (x, top, w, y + area[3] - top), "SOURCE POSITION")
    y = top + 20
    position = scene.position
    rows = [names]
    if not ui.use_import:
        rows += [("Vision", snap.visual), ("Agreement", snap.sync.value)]
    if position:
        board = position.board()
        fields = position.fen.split()
        rows += [
            ("Shown move", position.label),
            ("To move", "white" if board.turn else "black"),
            ("Castling", fields[2]),
            ("En passant", fields[3]),
            ("Counters", f"{fields[4]}, move {fields[5]}"),
        ]
    for name, value in rows:
        label(canvas, name, x + 10, y, 0.4, MUTED)
        label(canvas, clip(value, 0.4, w - 124), x + 116, y, 0.4, WHITE)
        y += 18
    if not position:
        return
    y += 6
    label(canvas, "FEN   (U copies it)", x + 10, y, 0.38, MUTED)
    text = position.fen
    while text and y < area[1] + area[3] - 38:
        part = text
        while width(part, 0.36) > w - 20:
            part = part[:-1]
        y += 16
        label(canvas, part, x + 10, y, 0.36, WHITE)
        text = text[len(part) :]
    if not position.past_known:
        for line in (
            "Earlier positions are not known,",
            "so repetitions can be missed.",
        ):
            y += 16
            label(canvas, line, x + 10, y, 0.36, AMBER)


def _card(canvas, area: Box, line: Candidate, chosen: bool, best: bool) -> None:
    x, y, w, h = area
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), CARD, -1)
    color = MINT if best else BLUE
    cv2.rectangle(canvas, (x, y), (x + 4, y + h - 1), color, -1)
    if chosen:
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), color, 1)
    label(canvas, f"{line.rank}", x + 14, y + 20, 0.45, MUTED)
    label(canvas, line.san[0], x + 34, y + 21, 0.6, WHITE, 2)
    label(canvas, line.score.text(), x + 122, y + 21, 0.55, color, 2)
    extra = f"{line.source} to {line.target}"
    if line.promotion:
        extra += f" = {line.promotion.upper()}"
    stats = (
        f"{line.move}   {extra}   depth {line.depth}/{line.seldepth}   "
        f"{count(line.nodes)} nodes   {count(line.nps)}/s   {line.time_ms / 1000:.2f} s"
    )
    label(canvas, clip(stats, 0.38, w - 212), x + 204, y + 20, 0.38, MUTED)
    size, step = (0.5, 22) if h > 110 else (0.42, 17)
    rows = max(1, (h - 30) // step)
    for n, text in enumerate(flow(line.words(), size, w - 28, rows)):
        label(canvas, text, x + 14, y + 24 + step * (n + 1), size, WHITE)


def _draw_ending(canvas, area: Box, over: Ending, position) -> None:
    """The result instead of recommendations. The final board stays visible."""
    title = "CHECKMATE" if over.winner else over.text.upper()
    winner = {1: "White wins", 0: "Draw", -1: "Black wins"}[over.winner]
    result = {1: "1-0", 0: "1/2-1/2", -1: "0-1"}[over.winner]
    _centered(canvas, area, title, -70, 1.3 if over.winner else 0.8, MINT)
    _centered(canvas, area, winner, -28, 0.9, WHITE)
    _centered(canvas, area, f"Result: {result}", 6, 0.65, WHITE)
    if position.moves:
        board = position.board()
        move = board.pop()
        _centered(canvas, area, f"Final move: {board.san(move)}", 36, 0.65, WHITE)
    note = "The game is over, no engine is asked. Go back to analyze again."
    _centered(canvas, area, note, 72, 0.42)


def draw_right(canvas, area: Box, scene: Scene) -> Hits:
    x, y, w, h = area
    status, result, ui = scene.status, scene.result, scene.ui
    _panel(canvas, area, f"ENGINE ANALYSIS   {status.identity.name}")
    label(
        canvas, status.state.value, x + 14, y + 26, 0.6,
        COLORS.get(status.state, MUTED), 2,
    )  # fmt: skip
    note = status.message or MEANING[status.state]
    if scene.reason and status.state is EngineState.WAITING_FOR_POSITION:
        note = scene.reason
    label(canvas, clip(note, 0.42, w - 28), x + 14, y + 47, 0.42, WHITE)
    goal = f"{ui.limits.preset}: {ui.limits.describe()}"
    goal = clip(goal, 0.42, 280)
    label(canvas, goal, x + w - 14 - width(goal, 0.42), y + 25, 0.42, MUTED)
    top = y + 60
    over = ending(scene.position.board()) if scene.position else None
    if over:
        _draw_ending(canvas, (x, top, w, h - 60), over, scene.position)
        return []
    if result is None:
        text = scene.reason or (
            "Waiting for the first lines" if ui.running else "Press G to start"
        )
        _centered(canvas, (x, top, w, h - 60), text, 0, 0.6, WHITE)
        return []
    best = result.best
    if best is None:
        return []
    label(canvas, "BEST MOVE", x + 14, top + 14, 0.38, MUTED)
    label(canvas, best.san[0], x + 14, top + 46, 1.0, MINT, 2)
    label(canvas, "EVAL FOR WHITE", x + 160, top + 14, 0.38, MUTED)
    label(canvas, best.score.text(), x + 160, top + 46, 1.0, WHITE, 2)
    mover = scene.position.board().turn if scene.position else True
    side, own = "White" if mover else "Black", best.score.seen_by(mover).text()
    facts = [
        f"{best.score.meaning()}.   {side} to move: {own}",
        f"depth {result.depth}, {result.time_ms / 1000:.2f} s"
        + ("  from the cache" if result.cached else "")
        + (f"  ({result.remark()})" if result.remark() else "")
        + ("" if result.final else "  not finished"),
    ]
    if best.wdl:
        facts.append(f"win/draw/loss {best.wdl.text()} % in engine self-play")
    if result.claims:
        facts[-1] = f"A draw may be claimed: {', '.join(result.claims)}"
    for n, text in enumerate(facts):
        color = AMBER if result.claims and n == len(facts) - 1 else WHITE
        label(
            canvas, clip(text, 0.39, w - 312), x + 300, top + 14 + 17 * n, 0.39,
            color if n else WHITE,
        )  # fmt: skip
    top += 60
    room = (y + h - top - 6) // max(3, len(result.lines))
    hits = []
    for n, line in enumerate(result.lines):
        box = x + 8, top + n * room, w - 16, room - 6
        _card(canvas, box, line, n == ui.line, n == 0)
        hits.append((box, ("line", n)))
    return hits


def controls(scene: Scene) -> list:
    ui, limits, settings = scene.ui, scene.ui.limits, scene.status.settings
    custom = limits.preset == CUSTOM

    def limit(value, unit=""):
        return "none" if value is None else f"{value:,}{unit}"

    return [
        [
            ("G  STOP" if ui.running else "G  START", ("key", "g"), ui.running),
            (f"P  {limits.preset}", ("key", "p"), False),
            ("-", ("key", "-"), False),
            (f"depth {limits.depth or 'free'}", ("ask", "depth"), custom),
            ("+", ("key", "+"), False),
            (f"L  {limits.multipv} lines", ("key", "l"), False),
            ("H  layout", ("key", "h"), False),
        ],
        [
            ("Z  back", ("key", "z"), False),
            ("X  step line", ("key", "x"), ui.ply > 0),
            (
                "B  source: " + ("import" if ui.use_import else "tracked game"),
                ("key", "b"),
                False,
            ),
            ("I  import", ("key", "i"), False),
            ("K  copy move", ("key", "k"), False),
            ("C  copy all", ("key", "c"), False),
        ],
        [
            (f"time {limit(limits.time_ms, ' ms')}", ("ask", "time_ms"), custom),
            (f"nodes {limit(limits.nodes)}", ("ask", "nodes"), custom),
            (f"threads {settings.threads}", ("ask", "threads"), False),
            (f"hash {settings.hash_mb} MiB", ("ask", "hash_mb"), False),
        ],
    ]


def draw_performance(canvas, scene: Scene) -> None:
    status, result = scene.status, scene.result
    size, hits, misses, rate = scene.cache
    parts = [
        ("ENGINE CPU", f"{status.health.cpu_cores:.1f} cores"),
        ("MEMORY", f"{status.health.memory_mib:.0f} MiB"),
        ("NODES", count(result.nodes) if result else "-"),
        ("NODES/S", count(result.nps) if result else "-"),
        ("SEARCH", f"{result.time_ms / 1000:.2f} s" if result else "-"),
        ("HASH FULL", f"{result.hashfull / 10:.1f}%" if result else "-"),
        (
            "CACHE",
            f"{size} kept, {hits} hits, {misses} misses"
            + (f", {100 * rate:.0f}%" if rate is not None else ""),
        ),
    ]
    x = 16
    for name, value in parts:
        label(canvas, name, x, 757, 0.38, MUTED)
        x += width(name, 0.38) + 8
        label(canvas, value, x, 757, 0.42, WHITE)
        x += max(70, width(value, 0.42)) + 22


def draw_keys(canvas) -> None:
    x, step = 16, (WIDTH - 32) // len(KEYS)
    for key, text in KEYS:
        label(canvas, key, x, 786, 0.46, MINT)
        label(canvas, text, x, 804, 0.38, MUTED)
        x += step


def page_engine(canvas, scene: Scene) -> Hits:
    ui, place = scene.ui, COMPACT if scene.ui.compact else EXPANDED
    result, line = scene.result, ui.frozen
    if place.left:
        draw_left(canvas, place.left, scene)
    title = "ANALYSIS BOARD"
    if ui.ply and line:
        n = ui.ply - 1
        title = (
            f"LINE {line.rank}, AFTER {line.numbers[n]} {line.san[n]}   "
            f"{ui.ply} of {len(line.san)}, the game does not move"
        )
    elif scene.position:
        title = f"ANALYSIS BOARD   {scene.position.label}"
    elif scene.placement:
        title = "LAST VALIDATED BOARD   not analyzed now"
    _panel(canvas, place.board, title)
    if scene.placement is None:
        _centered(canvas, place.board, "No position", -14, 0.8, WHITE)
        _centered(canvas, place.board, "I imports a FEN or a PGN.", 14)
        _centered(canvas, place.board, "Or start a game on page 2 with W.", 36)
    else:
        draw_board(canvas, place.board, scene.placement, scene.orientation, scene.last)
        if result and result.lines and not ui.ply:
            chosen = result.lines[min(ui.line, len(result.lines) - 1)]
            color = MINT if chosen.rank == 1 else BLUE
            draw_candidate(
                canvas, place.board, scene.position.board(), chosen, color,
                scene.orientation,
            )  # fmt: skip
    label(canvas, "EVAL", place.bar[0], place.bar[1] - 10, 0.36, MUTED)
    score = result.score if result else None
    draw_bar(canvas, place.bar, ui.bar, score, scene.orientation)
    hits = draw_right(canvas, place.right, scene)
    hits += chips(canvas, place.chips, controls(scene))
    draw_performance(canvas, scene)
    return hits


def page_diagnostics(canvas, scene: Scene) -> Hits:
    left, middle = (16, 92, 460, 600), (492, 92, 460, 600)
    right = (968, 92, 496, 600)
    status, result, request = scene.status, scene.result, scene.status.request
    identity, settings = status.identity, status.settings
    size, hits, misses, rate = scene.cache
    _panel(canvas, left, "ENGINE INSPECTOR")

    def ms(value):
        return "-" if value is None else f"{value:.1f} ms"

    started = bool(identity.name)
    sections = (
        ("ENGINE", (
            ("Name", identity.name or "-"),
            ("Release", identity.release or "-"),
            ("Network", identity.network or "-"),
            ("UCI handshake", "uciok and readyok received" if started else "no"),
            ("Process", f"running, id {status.pid}" if status.pid else "not running"),
            ("State", status.state.value),
        )),
        ("SETTINGS IN USE", (
            ("Threads, hash", f"{settings.threads}, {settings.hash_mb} MiB"),
            ("Preset", f"{scene.ui.limits.preset} ({scene.ui.limits.describe()})"),
            ("Lines", str(scene.ui.limits.multipv)),
        )),
        ("REQUEST", (
            ("Request id", str(request.id) if request else "none"),
            ("Position revision", str(request.revision) if request else "none"),
            ("Depth, selective", f"{result.depth}, {result.best.seldepth}"
             if result and result.best else "-"),
            ("Nodes, per second", f"{result.nodes:,}, {result.nps:,}"
             if result else "-"),
            ("Search time", ms(result.time_ms if result else None)),
            ("First lines after", ms(result.first_ms if result else None)),
            ("Hash full", f"{result.hashfull / 10:.1f}%" if result else "-"),
        )),
        ("COUNTERS", (
            ("Searches", str(status.searches)),
            ("Cancelled", f"{status.cancelled}, last took {ms(status.cancel_ms)}"),
            ("Late results", f"{status.stale} dropped"),
            ("Restarts", str(status.restarts)),
            ("Engine CPU, memory", f"{status.health.cpu_cores:.1f} cores, "
             f"{status.health.memory_mib:.0f} MiB"),
            ("Cache", f"{size} of {settings.cache_size}, {hits} hits, {misses} misses"
             + (f", {100 * rate:.0f}%" if rate is not None else "")),
        )),
    )  # fmt: skip
    x, y = left[0] + 12, left[1] + 20
    for title, rows in sections:
        label(canvas, title, x, y, 0.4, MINT)
        for name, value in rows:
            y += 18
            label(canvas, name, x, y, 0.4, MUTED)
            label(canvas, clip(value, 0.4, left[2] - 176), x + 160, y, 0.4, WHITE)
        y += 24
    label(canvas, "FEN", x, y, 0.4, MINT)
    text = request.position.fen if request else "-"
    label(canvas, clip(text, 0.36, left[2] - 24), x, y + 18, 0.36, WHITE)
    _panel(canvas, middle, "OPTIONS OF THIS ENGINE   default (range)")
    x, y = middle[0] + 12, middle[1] + 22
    for name, text in list(identity.options.items())[:29]:
        label(canvas, clip(name, 0.4, 170), x, y, 0.4, WHITE)
        label(canvas, clip(text, 0.38, 250), x + 184, y, 0.38, MUTED)
        y += 20
    if not identity.options:
        _centered(canvas, middle, "The engine has not started")
    _panel(canvas, right, "ENGINE EVENTS   newest first")
    y = right[1] + 22
    for event in reversed(status.events):
        for n, text in enumerate(wrap(event.text, 56)):
            if y > right[1] + right[3] - 10:
                return []
            if not n:
                clock = datetime.fromtimestamp(event.time).strftime("%H:%M:%S")
                label(canvas, clock, right[0] + 12, y, 0.38, MUTED)
            color = AMBER if event.failed else WHITE
            label(canvas, text, right[0] + 80, y, 0.38, color)
            y += 18
    return []
