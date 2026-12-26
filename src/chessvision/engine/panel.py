"""Keys, clicks and the choice of the position for the engine pages."""

import os
from dataclasses import replace
from time import perf_counter

from chessvision.live.view import message_line
from chessvision.tracking.tracker import Tracking

from .analysis_result import AnalysisResult
from .analysis_service import AnalysisService
from .engine_config import CUSTOM, MAX_LINES, PRESETS, EngineSettings
from .engine_events import EngineState
from .position import AnalysisPosition, NoPosition, from_fen, from_game, from_pgn
from .view import HELP, EngineUi, Scene, draw_keys, page_diagnostics, page_engine

PAGES = ("Engine", "Diagnostics")
GLIDE = 0.12  # Seconds in which the bar covers 63 percent of its way.
CONFIRM = (
    "Only for analysis boards, training and finished games, never for a game in "
    "progress. Press G again to confirm."
)


class EnginePanel:
    """Lives inside the tracking panel and reads its game, never changes it."""

    help = HELP

    def __init__(self, service: AnalysisService, tools, folder=None):
        self.service, self.tools, self.folder = service, tools, folder
        self.settings: EngineSettings = service.settings
        self.ui = EngineUi(limits=self.settings.limits())
        self.visible = False
        self.reading = None, (), ""  # Unconfirmed board, doubts and reason.
        self._asked: tuple | None = None  # Position and limits of the last request.
        self._shown: tuple | None = None  # Position of the last picture.
        self._time = perf_counter()

    # Pages.

    def show(self, visible: bool) -> None:
        """The process starts with the first visit. Searches need the page."""
        if visible and not self.visible:
            self.service.open()
        if self.visible and not visible:
            self._rest(EngineState.PAUSED, "Paused while another page is open.")
        self.visible = visible

    def close(self) -> None:
        self.service.close()

    def _rest(self, state: EngineState, message="", keep=False) -> None:
        self._asked = None
        self.service.cancel(state, message, keep)

    # Position.

    def position(self, snap, review: int | None) -> AnalysisPosition:
        if not self.ui.use_import:
            return from_game(snap, review)
        found = self.ui.imported
        if found is None:
            raise NoPosition("Nothing is imported yet. Press I.")
        moves = found.moves[: self.ui.cursor]
        label = f"{found.label}, move {len(moves)} of {len(found.moves)}"
        return AnalysisPosition(
            found.start, moves, label if found.moves else found.label
        )

    def update(self, snap, review: int | None):
        """Follow the shown position. Called for every picture of the page."""
        ui, reason, position = self.ui, "", None
        try:
            position = self.position(snap, review)
        except NoPosition as exc:
            reason = str(exc)
            if snap.state is Tracking.WAITING_FOR_STABILITY and not ui.use_import:
                more = [t for t in (self.reading[2], snap.assist) if t]
                reason = ". ".join(more) or reason
        shown = position.key if position else None
        if shown != self._shown:
            self._shown = shown
            ui.line, ui.ply, ui.frozen = 0, 0, None
        if ui.running and position is None:
            self._rest(EngineState.WAITING_FOR_POSITION, reason)
        elif ui.running:
            asked = position.key, ui.limits
            if asked != self._asked:
                self._asked = asked
                self.service.request(position, ui.limits)
        return position, reason

    def _result(self, position: AnalysisPosition | None) -> AnalysisResult | None:
        """Lines of another position are never shown."""
        found = self.service.status.result
        if found is None or position is None:
            return None
        return found if found.request.position.key == position.key else None

    # Commands. Each returns a short message or None.

    def key(self, key: str, snap, review) -> tuple[bool, str | None]:
        actions = {
            "g": self._toggle, "p": self._preset, "l": self._lines,
            "-": lambda: self._depth(-1), "+": lambda: self._depth(1),
            "=": lambda: self._depth(1),
            "v": self._next_line, "z": lambda: self._step(-1),
            "x": lambda: self._step(1), "b": self._source, "i": self._import,
            "u": self._copy_fen, "k": self._copy_move, "c": self._copy_all,
            "h": self._layout, "8": self._clear, "9": self._restart,
        }  # fmt: skip
        if key in ",." and self.ui.use_import:
            return True, self.browse(-1 if key == "," else 1)
        if key not in actions:
            return False, None
        self._now = snap, review
        return True, actions[key]()

    def click(self, action: tuple, snap, review) -> str | None:
        name, value = action
        if name == "key":
            return self.key(value, snap, review)[1]
        if name == "line":
            self.ui.line, self.ui.ply, self.ui.frozen = value, 0, None
            return None
        return self._ask(value)

    def _current(self) -> AnalysisPosition | None:
        try:
            return self.position(*self._now)
        except NoPosition:
            return None

    def _toggle(self) -> str | None:
        ui = self.ui
        if ui.running:
            ui.running = False
            busy = self.service.status.state is EngineState.ANALYZING
            state = EngineState.CANCELLED if busy else EngineState.PAUSED
            self._rest(state, keep=True)
            return "Analysis stopped."
        if not ui.use_import and not ui.confirmed:
            ui.confirmed = True
            return CONFIRM
        ui.running = True
        return None

    def _preset(self) -> str:
        now = PRESETS.index(self.ui.limits.preset)
        name = PRESETS[(now + 1) % len(PRESETS)]
        self.ui.limits = self.settings.limits(name)
        return f"{name}: {self.ui.limits.describe()}"

    def _change(self, **values) -> None:
        self.settings = replace(self.settings, **values)

    def _custom(self, **values) -> str:
        """Any own limit switches to CUSTOM."""
        base = self.ui.limits
        old = dict(depth=base.depth, time_ms=base.time_ms, nodes=base.nodes)
        self._change(custom=old | values)
        self.ui.limits = self.settings.limits(CUSTOM)
        return f"{CUSTOM}: {self.ui.limits.describe()}"

    def _depth(self, step: int) -> str:
        now = self.ui.limits.depth or 15 - step
        return self._custom(depth=max(1, min(60, now + step)))

    def _lines(self) -> str:
        self._change(multipv=self.settings.multipv % MAX_LINES + 1)
        self.ui.limits = replace(self.ui.limits, multipv=self.settings.multipv)
        return f"{self.settings.multipv} candidate lines"

    def _ask(self, name: str) -> str:
        memory = self.service.status.identity.ranges.get("Hash", (1, 4096))[1]
        prompts = {
            "depth": ("Depth, 0 for no limit", 0, 60),
            "time_ms": ("Time in milliseconds, 0 for no limit", 0, 600_000),
            "nodes": ("Nodes, 0 for no limit", 0, 2_000_000_000),
            "threads": ("Processor threads", 1, max(1, (os.cpu_count() or 2) - 1)),
            "hash_mb": ("Hash memory in MiB", 1, min(4096, memory)),
        }
        text, low, high = prompts[name]
        value = self.tools.number("Engine", text, low, high)
        if value is None:
            return "Nothing was changed."
        if name in ("threads", "hash_mb"):
            self._change(**{name: value})
            self.service.configure(self.settings)
            return f"{text}: {value}"
        try:
            return self._custom(**{name: value or None})
        except ValueError as exc:
            return str(exc)

    def _next_line(self) -> str | None:
        result = self._result(self._current())
        if not result or not result.lines:
            return "There are no lines yet."
        self.ui.line = (self.ui.line + 1) % len(result.lines)
        self.ui.ply, self.ui.frozen = 0, None
        return None

    def _step(self, step: int) -> str | None:
        """Walk along the chosen line. It stays as it was at the first step."""
        ui = self.ui
        if ui.frozen is None:
            result = self._result(self._current())
            if not result or not result.lines:
                return "There are no lines yet."
            if step < 0:
                return None
            ui.frozen = result.lines[min(ui.line, len(result.lines) - 1)]
        ui.ply = max(0, min(ui.ply + step, len(ui.frozen.san)))
        if ui.ply == 0:
            ui.frozen = None
        return None

    def _source(self) -> str:
        if self.ui.imported is None:
            return "Nothing is imported yet. Press I for a FEN or a PGN."
        self.ui.use_import = not self.ui.use_import
        if self.ui.running and not self.ui.use_import and not self.ui.confirmed:
            self.ui.running = False
            self._rest(EngineState.PAUSED)
        return "Source: " + ("import" if self.ui.use_import else "tracked game")

    def _import(self) -> str:
        """Independent of the tracked game. An empty field opens a PGN file."""
        text = self.tools.text(
            "Analyze a FEN or PGN",
            "Paste a FEN or a PGN. Leave it empty to choose a PGN file.",
            "",
        )
        if text is None:
            return "Nothing was imported."
        if not text.strip():
            path = self.tools.file("PGN", [("PGN", "*.pgn")], self.folder)
            if path is None:
                return "Nothing was imported."
            if path.stat().st_size > 5_000_000:
                return "The PGN file is too large."
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        text, note = text.strip(), ""
        try:
            if text and text.split()[0].count("/") == 7 and "." not in text:
                found = from_fen(text)
            else:
                found, number = from_pgn(text)
                note = f" The first of {number} games is used." if number > 1 else ""
                note += " , and . walk through the moves."
        except ValueError as exc:
            return f"Not imported: {exc}"
        self.ui.imported, self.ui.use_import = found, True
        self.ui.cursor = len(found.moves)
        return "Imported for analysis. The tracked game is unchanged." + note

    def browse(self, step: int) -> None:
        if self.ui.imported is not None:
            last = len(self.ui.imported.moves)
            self.ui.cursor = max(0, min(self.ui.cursor + step, last))

    def _copy(self, text: str, note: str) -> str:
        return note if self.tools.copy(text) else "The clipboard is not available."

    def _copy_fen(self) -> str:
        position = self._current()
        if position is None:
            return "There is no complete position to copy."
        return self._copy(position.fen, "Complete FEN copied.")

    def _copy_move(self) -> str:
        result = self._result(self._current())
        if not result or not result.best:
            return "There is no best move to copy."
        best = result.best
        return self._copy(f"{best.san[0]} ({best.move})", f"Copied: {best.san[0]}")

    def _copy_all(self) -> str:
        result = self._result(self._current())
        if not result:
            return "There is no analysis to copy."
        return self._copy(result.report(), "The analysis was copied as text.")

    def _layout(self) -> None:
        self.ui.compact = not self.ui.compact

    def _clear(self) -> str:
        return f"Cache cleared, {self.service.clear_cache()} entries."

    def _restart(self) -> str:
        self._asked = None
        self.service.restart()
        return "The engine is restarted."

    # Drawing.

    def scene(self, snap, review, orientation: str) -> Scene:
        position, reason = self.update(snap, review)
        result, ui, cache = self._result(position), self.ui, self.service.cache
        now = perf_counter()
        target = result.score.share if result and result.score else 0.5
        part = 1 - 2.718281828 ** (-(now - self._time) / GLIDE)
        ui.bar, self._time = ui.bar + part * (target - ui.bar), now
        placement, last = None, ()
        if position is not None:
            board = position.board()
            placement = board.board_fen()
            if position.moves:
                last = position.moves[-1][:2], position.moves[-1][2:4]
        elif snap.node and not ui.use_import:
            placement = snap.node.position.placement
        if ui.ply and ui.frozen:
            move = ui.frozen.uci[ui.ply - 1]
            placement, last = ui.frozen.boards[ui.ply - 1], (move[:2], move[2:4])
        return Scene(
            snap, ui, self.service.status, position, result, reason, placement, last,
            orientation, (len(cache), cache.hits, cache.misses, cache.hit_rate),
            self.reading,
        )  # fmt: skip

    def compose(self, canvas, page, snap, review, orientation, message, color) -> list:
        scene = self.scene(snap, review, orientation)
        draw = page_engine if page == 0 else page_diagnostics
        hits = draw(canvas, scene)
        message_line(canvas, message, color)
        draw_keys(canvas)
        return hits
