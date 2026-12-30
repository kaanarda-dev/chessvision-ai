"""Play a recorded or drawn-up story through the tracker, step by step."""

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from chessvision import __version__
from chessvision.dataset import manifest as io
from chessvision.live.models import State as Visual
from chessvision.live.view import HEIGHT, WIDTH, message_line
from chessvision.visualization.render import INK, MINT, MUTED, WHITE, label

from .events import Kind, Observation
from .fen_manager import Position, parse
from .pgn_exporter import games
from .scenarios import scenarios, seen
from .settings import TrackingSettings
from .tracker import Tracker
from .view import Ui, inside, page_inspector, page_tracking

AFTER = 0.95  # Seconds between two readings, longer than the grace time.
KEYS = (
    ("N or .", "next reading"),
    ("B or ,", "one reading back"),
    ("SPACE", "play / stop"),
    ("0", "to the start"),
    ("TAB", "decision or game view"),
    ("O", "turn board"),
    ("J", "next story"),
    ("Q", "close"),
)


@dataclass(frozen=True)
class Step:
    """Either a new start position or one confirmed reading."""

    start: Position | None = None
    seen: Observation | None = None


@dataclass(frozen=True)
class Story:
    name: str
    steps: tuple[Step, ...]


def demos() -> list[Story]:
    return [
        Story(
            name,
            (Step(start=parse(fen)), *(Step(seen=o) for o in readings)),
        )
        for name, (fen, readings) in scenarios().items()
    ]


def from_pgn(text: str) -> list[Story]:
    """The main line of every game as if every position had been seen."""
    out = []
    for number, game in enumerate(games(text), 1):
        board = game.board()
        start, places = parse(board.fen()), [board.board_fen()]
        for move in game.mainline_moves():
            board.push(move)
            places.append(board.board_fen())
        steps = (Step(start=start), *(Step(seen=o) for o in seen(places)))
        out.append(Story(f"PGN game {number}", steps))
    return out


def from_session(path: Path) -> list[Story]:
    """The readings of a saved session, with its games at the same moments."""
    try:
        data = io.read(path)
        rows = [
            (o["time"], 1, Step(seen=Observation(**o))) for o in data["observations"]
        ]
        for event in data["events"]:
            if event["kind"] != Kind.GAME_STARTED.value:
                continue
            raw = data["nodes"][event["node"]]["position"]
            start = Position(raw["fen"], frozenset(raw["unknown"]), raw["assumed"])
            parse(start.describe())
            rows.append((event["time"], 2, Step(start=start)))
    except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
        raise ValueError(f"Not a valid session: {exc!r}") from exc
    if not rows:
        raise ValueError("The session holds no readings")
    steps = tuple(r[2] for r in sorted(rows, key=lambda r: r[:2]))
    return [Story(path.parent.name, steps)]


def play(story: Story, count: int, settings: TrackingSettings | None = None) -> Tracker:
    """The tracker after the first count steps. Same input, same result."""
    tracker = Tracker(settings)
    clock = 0.0
    for step in story.steps[:count]:
        if step.start is not None:
            tracker._begin(step.start, "start of the story")
            continue
        clock = max(clock, step.seen.time)
        tracker.look(Visual.STABLE, clock)
        tracker.observe(step.seen)
        tracker.tick(clock + AFTER)
    return tracker


def report(story: Story) -> dict:
    """All decisions of a story as plain data."""
    snap = play(story, len(story.steps)).snapshot()
    return dict(
        story=story.name,
        decisions=[
            dict(
                seen=d.observation.placement,
                changed=d.changed,
                stage=d.stage,
                result=d.result,
                accepted=d.accepted,
                reason=d.reason,
                options=[o.text for o in d.options],
                fen=d.fen_after,
                milliseconds=round(d.milliseconds, 3),
            )
            for d in snap.decisions
        ],
        state=snap.state.value,
        fen=snap.position.describe() if snap.position else None,
        moves=[r.san for r in snap.rows],
    )


class InspectorApp:
    def __init__(self, stories: list[Story], position=(40, 20)):
        if not stories:
            raise ValueError("There is nothing to play")
        self.stories, self.index, self.position = stories, 0, position
        self.window = f"ChessVision-Track-{os.getpid()}"
        self.ui, self.orientation = Ui(page=2), "white"
        self.playing, self._due = False, 0.0
        self.go(1)

    @property
    def story(self) -> Story:
        return self.stories[self.index]

    def go(self, count: int) -> None:
        self.count = max(1, min(count, len(self.story.steps)))
        self.snap = play(self.story, self.count).snapshot()

    def key(self, code: int) -> bool:
        key = chr(code & 255).lower()
        if key in ("q", "\x1b"):
            return False
        if key in ("n", "."):
            self.go(self.count + 1)
        elif key in ("b", ","):
            self.go(self.count - 1)
        elif key == "0":
            self.go(1)
        elif key == " ":
            self.playing, self._due = not self.playing, perf_counter() + 1
        elif key == "\t":
            self.ui.page = 1 if self.ui.page == 2 else 2
        elif key == "o":
            self.orientation = "black" if self.orientation == "white" else "white"
        elif key == "j":
            self.index = (self.index + 1) % len(self.stories)
            self.playing = False
            self.go(1)
        return True

    def _mouse(self, event, x, y, flags, data) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            action = inside(self.hits, x, y)
            if action and action[0] == "row":
                self.ui.review = action[1]

    def render(self) -> np.ndarray:
        if self.playing and perf_counter() >= self._due:
            self.go(self.count + 1)
            self._due = perf_counter() + 1
            self.playing = self.count < len(self.story.steps)
        canvas = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
        label(canvas, "ChessVision AI", 16, 34, 0.8, WHITE, 2)
        label(canvas, f"Tracking Inspector   v{__version__}", 226, 33, 0.5, MUTED)
        label(
            canvas,
            f"Story {self.index + 1} of {len(self.stories)}: {self.story.name}     "
            f"step {self.count} of {len(self.story.steps)}     {self.snap.state.value}",
            16, 62, 0.5, MINT,
        )  # fmt: skip
        self.hits = []
        if self.ui.page == 2:
            page_inspector(canvas, self.snap, self.ui, self.orientation)
        else:
            if self.ui.review is not None and self.ui.review >= len(self.snap.rows):
                self.ui.review = None
            stats = dict(median_ms={}, p95_ms={})
            self.hits = page_tracking(
                canvas, None, self.snap, self.ui, self.orientation, stats
            )
        message_line(canvas, "Recorded readings. Nothing is captured here.")
        for n, (key, text) in enumerate(KEYS):
            label(canvas, key, 16 + 180 * n, 786, 0.46, MINT)
            label(canvas, text, 16 + 180 * n, 804, 0.4, MUTED)
        return canvas

    def run(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setWindowTitle(self.window, "ChessVision AI - Tracking Inspector")
        cv2.moveWindow(self.window, *self.position)
        self.hits = []
        cv2.setMouseCallback(self.window, self._mouse)
        try:
            while True:
                cv2.imshow(self.window, self.render())
                code = cv2.waitKey(40)
                if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if code != -1 and not self.key(code):
                    break
        finally:
            cv2.destroyAllWindows()
