"""Keys and clicks of the tracking pages. Commands run on the tracking thread."""

from pathlib import Path
from time import perf_counter

import numpy as np

from chessvision.live.view import HEIGHT, WIDTH, draw_header, message_line
from chessvision.specialist.dialogs import Dialogs
from chessvision.visualization.render import INK

from . import session
from .service import TrackingService
from .view import (
    PAGES,
    Ui,
    draw_tabs,
    draw_track_keys,
    inside,
    page_inspector,
    page_keys,
    page_sessions,
    page_tracking,
    reading,
)

AGAIN = 2.5  # Seconds for the second press of a key that needs two.


def keep(tracker, root: Path) -> str:
    """Save the session if it holds anything. Returns a note for the user."""
    if not len(tracker.tree):
        return ""
    return f" The old session was saved: {session.save(tracker, root).parent.name}"


class TrackingPanel:
    def __init__(
        self,
        service: TrackingService,
        folder: Path | None = None,
        tools=None,
        engine=None,
    ):
        self.service, self.tools = service, tools or Dialogs()
        self.folder = folder or session.folder()
        self.ui = Ui()
        self.hits: list = []
        self.engine = None  # Optional EnginePanel, it only reads the game.
        self.pages = PAGES
        if engine is not None:
            self.attach(engine)
        self._pressed, self._until = "", 0.0
        self._saved = 0  # Positions in the tree at the last save.

    @property
    def page(self) -> int:
        return self.ui.page

    def attach(self, service) -> None:
        """Add the engine pages. Without them nothing else changes."""
        from chessvision.engine.panel import PAGES as MORE
        from chessvision.engine.panel import EnginePanel

        self.engine = EnginePanel(service, self.tools, self.folder)
        self.pages = PAGES + MORE

    def show(self, page: int) -> None:
        self.ui.page = page % len(self.pages)
        if self.engine:
            self.engine.show(self.ui.page >= len(PAGES))
        if self.ui.page == 4:
            self._list()

    def _list(self) -> None:
        self.ui.sessions = [(p, session.summary(p)) for p in session.saved(self.folder)]

    def _twice(self, key: str) -> bool:
        """True on the second press in a row."""
        now = perf_counter()
        good = self._pressed == key and now < self._until
        self._pressed, self._until = ("" if good else key), now + AGAIN
        return good

    # Commands. Each returns a short message or None.

    def key(self, key: str) -> tuple[bool, str | None]:
        """Returns whether the key belongs to tracking, and a message."""
        if key != self._pressed:
            self._pressed = ""
        actions = {
            "w": self._new, "i": self._import, "u": self._copy, "e": self._export,
            "y": self._accept, "j": self._next, "\r": self._choose, "\n": self._choose,
            "a": self._save, "0": self._reset,
            ",": lambda: self._browse(-1), ".": lambda: self._browse(1),
            "\t": lambda: self.show(self.ui.page + 1),
        }  # fmt: skip
        if key and key in "1234567"[: len(self.pages)]:
            self.show(int(key) - 1)
            return True, None
        if self.engine and self.engine.visible:
            used, text = self.engine.key(key, self.service.snapshot, self.ui.review)
            if used:
                return True, text
        if key not in actions:
            return False, None
        return True, actions[key]()

    def _new(self) -> str | None:
        snap = self.service.snapshot
        if snap.rows and not self._twice("w"):
            return "Press W again to start a new game. This one stays in the session."
        self.ui.review = None

        def run(tracker):
            tracker.new_game()
            if tracker.tree[tracker.current].position.complete:
                return "New game from the standard start."
            return "Game started. Set what the picture cannot show on page 2."

        self.service.submit(run)
        if self.ui.page == 0:
            self.show(1)

    def _import(self) -> str | None:
        """FEN or PGN typed or pasted. An empty field opens a PGN file."""
        position = self.service.snapshot.position
        text = self.tools.text(
            "FEN or PGN",
            "Paste a FEN or a PGN. Leave it empty to choose a PGN file.",
            position.describe() if position else "",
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
        self.ui.review = None
        text = text.strip()
        # Only the first field of a FEN has seven slashes and no dots.
        if text.split()[0].count("/") == 7 and "." not in text:

            def run(tracker):
                tracker.set_fen(text)
                return "The FEN is the new start position."

        else:

            def run(tracker):
                return f"{tracker.load_pgn(text)} game(s) imported."

        self.service.submit(run)
        return None

    def _copy(self) -> str:
        snap = self.service.snapshot
        position = snap.position
        if position and position.complete:
            text, note = position.full_fen, "Complete FEN copied."
        elif position or snap.seen:
            text = position.placement if position else snap.seen
            note = "Only the pieces were copied. The other FEN fields are not known."
        else:
            return "There is no position to copy yet."
        return note if self.tools.copy(text) else "The clipboard is not available."

    def _export(self) -> None:
        def run(tracker):
            return f"Exported locally: {session.export(tracker, self.folder).name}"

        self.service.submit(run)

    def _accept(self) -> str | None:
        if not self._twice("y"):
            return "Press Y again to continue from the seen board as a new start."
        self.ui.review = None

        def run(tracker):
            tracker.resynchronize()
            return "New start from the seen board. The old game is kept."

        self.service.submit(run)
        return None

    def _next(self) -> str | None:
        if not self.service.snapshot.options:
            return "There is nothing to choose now."
        self.ui.option += 1
        self.show(1)
        return None

    def _choose(self, index: int | None = None) -> str | None:
        options = self.service.snapshot.options
        if not options:
            return "There is nothing to choose now."
        index = self.ui.option % len(options) if index is None else index
        wanted = options[index]
        self.ui.option = 0

        def run(tracker):
            # The board may have changed since the list was drawn.
            if wanted not in tracker.options:
                raise ValueError("The board changed. Look at the list again.")
            tracker.choose(tracker.options.index(wanted))
            return f"Chosen: {wanted.text}"

        self.service.submit(run)
        return None

    def _save(self) -> None:
        def run(tracker):
            path = session.save(tracker, self.folder)
            self._saved = len(tracker.tree)
            return f"Session saved locally: {path.parent.name}"

        self.service.submit(run)
        self.service.submit(lambda tracker: self._list())

    def _reset(self) -> str | None:
        if len(self.service.tracker.tree) and not self._twice("0"):
            return "Press 0 again to reset tracking. The session is saved first."
        self.ui = Ui(self.ui.page, sessions=self.ui.sessions)

        def run(tracker):
            note = keep(tracker, self.folder)
            tracker.reset()
            self._saved = 0
            return "Tracking is empty." + note

        self.service.submit(run)
        return None

    def _load(self, index: int) -> None:
        path = self.ui.sessions[index][0]
        self.ui.review = self.ui.decision = None

        def run(tracker):
            note = (
                keep(tracker, self.folder) if len(tracker.tree) != self._saved else ""
            )
            session.load(tracker, path)
            self._saved = len(tracker.tree)
            return "Session loaded." + note

        self.service.submit(run)
        self.show(1)

    def _browse(self, step: int) -> None:
        """Look at earlier moves or decisions. The game does not change."""
        ui, snap = self.ui, self.service.snapshot
        if ui.page == 2:
            last = len(snap.decisions) - 1
            now = last if ui.decision is None else min(ui.decision, last)
            now = max(0, now + step)
            ui.decision = None if now >= last else now
            return
        if ui.page == 0:
            self.show(1)
        here = -1
        if snap.node:
            here = next(
                (i for i, r in enumerate(snap.rows) if r.node == snap.node.id), -1
            )
        now = here if ui.review is None else ui.review
        now = max(-1, min(now + step, len(snap.rows) - 1))
        ui.review = None if now == here else now

    def click(self, x: int, y: int) -> str | None:
        action = inside(self.hits, x, y)
        if action is None:
            return None
        name, *values = action
        if name == "page":
            self.show(values[0])
        elif self.engine and self.engine.visible:
            return self.engine.click(action, self.service.snapshot, self.ui.review)
        elif name == "row":
            self.ui.review = values[0]
            self._browse(0)
        elif name == "option":
            return self._choose(values[0])
        elif name == "session":
            self._load(values[0])
        elif name == "supply":
            field, value = values
            self.service.submit(lambda t: t.supply(**{field: value}))
        elif name == "counters":
            self.service.submit(lambda t: t.supply(halfmove="0", fullmove="1"))
        return None

    def wheel(self, down: bool) -> None:
        if self.engine and self.engine.visible and self.engine.ui.use_import:
            self.engine.browse(1 if down else -1)
        elif self.ui.page in (1, 2, 5, 6):
            self._browse(1 if down else -1)

    def diagnosis(self, state) -> dict:
        """The game side of a requested diagnostic snapshot."""
        from .diagnosis import describe

        return describe(self.service.snapshot, state, self.service.settings)

    def close(self) -> None:
        """Keep moves that were not saved yet. Pictures are never stored."""

        def run(tracker):
            if any(n.parent is not None for n in tracker.tree.nodes) and (
                len(tracker.tree) != self._saved
            ):
                session.save(tracker, self.folder)

        try:
            self.service.submit(run)
            self.service.flush(5)
        finally:
            self.service.close()
            if self.engine:
                self.engine.close()

    # Drawing.

    def tabs(self, canvas) -> None:
        """On top of the recognition page."""
        self.hits = draw_tabs(canvas, self.ui.page, self.service.snapshot, self.pages)

    def compose(self, view, orientation, where, message, color, replay) -> np.ndarray:
        canvas = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
        snap, ui = self.service.snapshot, self.ui
        if ui.review is not None and ui.review >= len(snap.rows):
            ui.review = None
        draw_header(canvas, view, where, replay)
        hits = draw_tabs(canvas, ui.page, snap, self.pages)
        if ui.page >= len(PAGES):
            self.engine.reading = reading(view, orientation)
            hits += self.engine.compose(
                canvas, ui.page - len(PAGES), snap, ui.review, orientation,
                message, color,
            )  # fmt: skip
            self.hits = hits
            return canvas
        if ui.page == 1:
            stats = self.service.stats.snapshot()
            hits += page_tracking(
                canvas, view, snap, ui, orientation, stats, self.service.dropped
            )
        elif ui.page == 2:
            hits += page_inspector(canvas, snap, ui, orientation)
        elif ui.page == 3:
            hits += page_keys(canvas, self.engine.help if self.engine else ())
        elif ui.page == 4:
            hits += page_sessions(canvas, snap, ui)
        self.hits = hits
        message_line(canvas, message, color)
        draw_track_keys(canvas)
        return canvas


__all__ = ["TrackingPanel"]
