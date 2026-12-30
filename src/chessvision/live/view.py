"""Draw the three live views on a separate canvas. Frames are never changed."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from chessvision import __version__
from chessvision.detection.models import Box
from chessvision.evaluation.real.views import drawn
from chessvision.visualization.render import INK, MINT, MUTED, PANEL, WHITE, label

from .confidence import suspicious_kings
from .controller import View
from .explain import objections
from .models import State

WIDTH, HEIGHT = 1480, 838
LIVE: Box = (16, 92, 640, 600)
BOARD: Box = (672, 92, 440, 440)
INFO: Box = (1128, 92, 336, 600)
AMBER, RED, BLUE = (60, 180, 250), (80, 80, 235), (235, 170, 90)
COLORS = {
    State.STABLE: MINT,
    State.UNSTABLE: AMBER,
    State.ANALYZING: BLUE,
    State.DETECTED: BLUE,
    State.LOST: RED,
    State.SEARCHING: MUTED,
    State.PAUSED: MUTED,
}
MEANING = {
    State.STABLE: "Confirmed. This is the current position.",
    State.UNSTABLE: "Not confirmed. Something is moving or unclear.",
    State.ANALYZING: "Reading agrees. Waiting until it has settled.",
    State.DETECTED: "Board found. First reading.",
    State.LOST: "The board is no longer visible.",
    State.SEARCHING: "Looking for a chessboard.",
    State.PAUSED: "Capture is off. Press SPACE to start.",
}
REASONS = dict(
    low_confidence="low score",
    crossing="something crosses its edge",
    displaced="piece is off its place",
)
KEYS = (
    (
        ("SPACE", "start / pause"),
        ("R", "select region"),
        ("F", "full monitor"),
        ("N", "next monitor"),
        ("O", "turn board"),
        ("D", "auto detection"),
        ("T", "read again"),
        ("M", "backend"),
    ),
    (
        ("G", "grid"),
        ("K", "coordinates"),
        ("L", "piece labels"),
        ("C", "scores"),
        ("X", "changes"),
        ("B", "board view"),
        ("H", "diagnostics"),
        ("Z", "zoom"),
        ("V", "clean"),
        ("P", "inspect"),
        ("S", "diagnosis"),
        ("Q Q", "exit"),
    ),
)


@dataclass
class Options:
    box: bool = True
    grid: bool = False
    coordinates: bool = False
    labels: bool = False
    scores: bool = False
    changes: bool = True
    hud: bool = True
    board: bool = True
    zoom: bool = True
    clean: bool = False
    inspect: bool = True
    selected: str | None = None


@dataclass(frozen=True)
class Placed:
    """Where part of a frame was drawn, to map a click back to the frame."""

    left: float
    top: float
    scale: float
    x: int
    y: int
    w: int
    h: int

    def to_canvas(self, x: float, y: float) -> tuple[int, int]:
        return (
            round(self.x + (x - self.left) * self.scale),
            round(self.y + (y - self.top) * self.scale),
        )

    def to_frame(self, x: int, y: int) -> tuple[float, float] | None:
        if not (self.x <= x < self.x + self.w and self.y <= y < self.y + self.h):
            return None
        return (
            self.left + (x - self.x) / self.scale,
            self.top + (y - self.y) / self.scale,
        )


@lru_cache(maxsize=16)
def _drawn(ids: bytes, orientation: str, size: int) -> np.ndarray:
    values = np.frombuffer(ids, np.int64)
    return drawn(values, dict(orientation=orientation), size)


def board_picture(ids, orientation: str, size: int) -> np.ndarray:
    """The reading in the project's own artwork, right or wrong."""
    image = _drawn(np.asarray(ids, np.int64).tobytes(), orientation, size)
    return image.copy()


def fit(image: np.ndarray, area: Box, part: Box | None = None):
    """Scaled part of a frame, centered inside an area of the canvas."""
    x, y, w, h = part or (0, 0, image.shape[1], image.shape[0])
    ax, ay, aw, ah = area
    scale = min(aw / w, ah / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(image[y : y + h, x : x + w], size, interpolation=method)
    left, top = ax + (aw - size[0]) // 2, ay + (ah - size[1]) // 2
    return small, Placed(x, y, scale, left, top, *size)


def around(box: Box, shape) -> Box:
    x, y, w, h = box
    pad = round(0.06 * max(w, h))
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(shape[1], x + w + pad), min(shape[0], y + h + pad)
    return left, top, right - left, bottom - top


def corners(image, a, b, color, thick=2) -> None:
    """Corner marks, so that the piece itself stays visible."""
    n = max(4, (b[0] - a[0]) // 4)
    for x, y, dx, dy in (
        (a[0], a[1], n, n),
        (b[0], a[1], -n, n),
        (a[0], b[1], n, -n),
        (b[0], b[1], -n, -n),
    ):
        cv2.line(image, (x, y), (x + dx, y), color, thick, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, y + dy), color, thick, cv2.LINE_AA)


def _panel(canvas, area: Box, title: str) -> None:
    x, y, w, h = area
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), PANEL, -1)
    label(canvas, title, x, y - 10, 0.45, MUTED)


def _centered(canvas, area: Box, text: str, dy=0, size=0.55, color=MUTED) -> None:
    x, y, w, h = area
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]
    label(canvas, text, x + max(8, (w - width) // 2), y + h // 2 + dy, size, color)


def _marks(canvas, state, options: Options, where) -> None:
    """Marks shared by both boards. where(prediction) gives two corners."""
    kings = set() if state.raw is None else set(suspicious_kings(state.raw))
    for i, s in enumerate(state.squares):
        a, b = where(i, s)
        inner = (a[0] + 2, a[1] + 2), (b[0] - 3, b[1] - 3)
        if s.changed and options.changes:
            corners(canvas, *inner, BLUE)
        if i in kings:
            cv2.rectangle(canvas, *inner, RED, 2)
        if s.uncertain:
            corners(canvas, *inner, AMBER, 3)
            label(canvas, "?", b[0] - 15, a[1] + 18, 0.55, AMBER, 2)
        if options.selected == s.square and options.inspect:
            cv2.rectangle(canvas, a, (b[0] - 1, b[1] - 1), WHITE, 2)


def draw_live(canvas, view: View, options: Options) -> Placed | None:
    area, state, frame = LIVE, view.state, view.frame
    _panel(canvas, area, "LIVE INPUT")
    if frame is None:
        _centered(canvas, area, "Press SPACE to start", -16, 0.95, WHITE)
        _centered(canvas, area, "Nothing is captured before that.", 22)
        _centered(canvas, area, "R selects only the board area of the screen.", 50)
        return None
    current = view.running and state.box is not None and state.epoch == frame.epoch
    part = None
    if current and options.zoom:
        part = around(state.box, frame.image.shape)
        if part[2] < 1 or part[3] < 1:
            part = None
    small, placed = fit(frame.image, area, part)
    if not view.running:
        small = (small * 0.45).astype(np.uint8)
    canvas[placed.y : placed.y + placed.h, placed.x : placed.x + placed.w] = small
    if not view.running:
        _centered(canvas, area, "PAUSED", 0, 1.0, WHITE)
        return placed
    if not current or options.clean:
        return placed
    x, y, w, h = state.box
    a, b = placed.to_canvas(x, y), placed.to_canvas(x + w, y + h)
    if options.box:
        cv2.rectangle(canvas, a, b, COLORS[state.state], 2)
    if options.grid:
        for i in range(1, 8):
            u, v = placed.to_canvas(x + w * i / 8, y + h * i / 8)
            cv2.line(canvas, (u, a[1]), (u, b[1]), MINT, 1)
            cv2.line(canvas, (a[0], v), (b[0], v), MINT, 1)

    def where(i, s):
        x, y, w, h = s.box
        return placed.to_canvas(x, y), placed.to_canvas(x + w, y + h)

    _marks(canvas, state, options, where)
    for i, s in enumerate(state.squares):
        (u, v), (_, end) = where(i, s)
        lines = []
        if options.coordinates:
            lines.append(s.square)
        if options.labels and s.class_id:
            lines.append(f"{s.color[0]} {s.piece}")
        if options.scores:
            lines.append(f"{100 * s.confidence:.0f}")
        for n, text in enumerate(lines):
            at = u + 3, end - 5 - 12 * (len(lines) - 1 - n)
            label(canvas, text, *at, 0.36, (0, 0, 0), 3)
            label(canvas, text, *at, 0.36, WHITE)
    return placed


def draw_board(canvas, view: View, options: Options) -> bool:
    """What the recognizer believes. Returns whether squares can be clicked."""
    area, state = BOARD, view.state
    x, y, w, h = area
    _panel(canvas, area, "RECONSTRUCTED BOARD   (own artwork)")
    if not options.board:
        _centered(canvas, area, "Hidden. Press B to show it.")
        return False
    color = COLORS[state.state]
    if state.raw is None:
        if state.last_stable is not None:
            old = board_picture(state.last_stable, state.orientation, w)
            gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
            canvas[y : y + h, x : x + w] = (gray[:, :, None] * 0.35).astype(np.uint8)
            _centered(canvas, area, "OLD POSITION, NOT CURRENT", 0, 0.7, RED)
        else:
            _centered(canvas, area, "No board")
        return False
    canvas[y : y + h, x : x + w] = board_picture(state.raw, state.orientation, w)
    unit = w // 8

    def where(i, s):
        row, col = divmod(i, 8)
        a = x + col * unit, y + row * unit
        return a, (a[0] + unit, a[1] + unit)

    if not options.clean:
        _marks(canvas, state, options, where)
    cv2.rectangle(canvas, (x - 3, y - 3), (x + w + 2, y + h + 2), color, 3)
    return True


def draw_status(canvas, view: View, options: Options) -> None:
    """State in words below the board, then remarks and the chosen square."""
    x, y, w, h = BOARD
    state, y = view.state, y + h + 28
    label(canvas, state.state.value, x, y, 0.75, COLORS[state.state], 2)
    label(canvas, state.message or MEANING[state.state], x, y + 24, 0.45, WHITE)
    y += 48
    if not options.clean:
        for text in objections(state)[:3]:
            label(canvas, text[:62], x, y, 0.45, AMBER)
            y += 18
        y += 4
    for text in state.warnings[:2] if not options.clean else ():
        label(canvas, f"Note: {text}", x, y, 0.43, AMBER)
        y += 18
    chosen = state.square(options.selected) if options.selected else None
    if not options.inspect or options.clean:
        return
    if chosen is None:
        if state.squares:
            label(canvas, "Click a square to inspect it.", x, y, 0.42, MUTED)
        return
    name = f"{chosen.color} {chosen.piece}" if chosen.color else "empty"
    kind = "Softmax" if state.kind == "softmax" else "separation"
    label(canvas, f"{chosen.square}   {name}", x, y, 0.55, WHITE, 2)
    parts = [
        f"{kind} {chosen.confidence:.4f}   margin {chosen.margin:.4f}"
        + ("" if chosen.entropy is None else f"   entropy {chosen.entropy:.4f}"),
        "best three: " + ", ".join(f"{n} {v:.3f}" for n, v in chosen.top)
        if chosen.top
        else f"next: {chosen.second}",
        f"check: {', '.join(REASONS[r] for r in chosen.uncertain) or 'no objection'}"
        + (", overlay found" if chosen.grade == "partly" else ""),
        f"frame {chosen.frame_id}   box {chosen.box}   A score is no probability.",
    ]
    for n, text in enumerate(parts):
        label(canvas, text, x, y + 18 * (n + 1), 0.4, MUTED)


def draw_info(canvas, view: View, options: Options, stats: dict, system) -> None:
    _panel(canvas, INFO, "DIAGNOSTICS")
    x, y, w, h = INFO
    if not options.hud or options.clean:
        _centered(canvas, INFO, "Hidden. Press H to show it.")
        return
    state, engine = view.state, view.engine
    fps, median, p95 = stats["fps"], stats["median_ms"], stats["p95_ms"]

    def ms(name):
        if name not in median:
            return "-"
        return f"{median[name]:.1f}  (p95 {p95[name]:.1f})"

    memory = engine.gpu_memory_mib() if engine else None
    low = sum("low_confidence" in s.uncertain for s in state.squares)
    box = "-" if state.box is None else f"{state.box[2]} x {state.box[3]} px"
    found = state.detection_confidence
    score = state.recognition_confidence
    sections = (
        (
            "MODEL",
            (
                ("Name", engine.name.split(" (")[0] if engine else "loading"),
                ("Backend", engine.backend if engine else "-"),
                ("Device", engine.info.get("gpu", engine.device) if engine else "-"),
            ),
        ),
        (
            "RATES PER SECOND",
            (
                ("Capture", f"{fps['capture']:.1f}"),
                ("Recognition", f"{fps['recognition']:.1f}"),
                ("Model runs", f"{fps['inference']:.1f}"),
                ("Detection", f"{fps['detection']:.1f}"),
                ("Display", f"{fps['display']:.1f}"),
                ("New positions", f"{fps['stable']:.2f}"),
            ),
        ),
        (
            "MEDIAN MILLISECONDS",
            (
                ("Capture", ms("capture")),
                ("Detection", ms("detection")),
                ("Grid and resize", ms("grid")),
                ("Preprocessing", ms("preprocess")),
                ("Model", ms("inference")),
                ("Capture to result", ms("active_end_to_end")),
            ),
        ),
        (
            "BOARD",
            (
                ("Size", box),
                ("Bottom side", f"{state.orientation} (set by you)"),
                ("Detection score", "-" if found is None else f"{found:.3f}"),
                ("Lowest square score", "-" if score is None else f"{score:.4f}"),
                ("Low score squares", str(low)),
                ("Pieces", str(state.pieces)),
            ),
        ),
        (
            "COMPUTER",
            (
                ("CPU, RAM", f"{system.cpu:.0f}%, {system.memory_mib:.0f} MiB"),
                ("GPU memory", "-" if memory is None else f"{memory:.0f} MiB"),
            ),
        ),
    )
    y += 20
    for title, rows in sections:
        label(canvas, title, x + 14, y, 0.4, MINT)
        for name, value in rows:
            y += 18
            label(canvas, name, x + 14, y, 0.41, MUTED)
            label(canvas, value, x + 156, y, 0.41, WHITE)
        y += 23


def draw_header(canvas, view: View, where: str, replay=False) -> None:
    label(canvas, "ChessVision AI", 16, 34, 0.8, WHITE, 2)
    label(canvas, f"Live Recognition   v{__version__}", 226, 33, 0.5, MUTED)
    on = view.running
    text = "CAPTURE ON" if on else "READY, CAPTURE OFF"
    if replay:
        text = "PLAYING RECORDING" if on else "READY"
    cv2.circle(canvas, (680, 28), 6, RED if on else MINT, -1, cv2.LINE_AA)
    label(canvas, text, 696, 33, 0.5, WHITE)
    label(canvas, where, 900, 33, 0.45, MUTED)


def message_line(canvas, message: str, color=MINT) -> None:
    y = 724
    if message:
        cv2.rectangle(canvas, (16, y - 16), (WIDTH - 17, y + 12), PANEL, -1)
        label(canvas, message, 28, y + 3, 0.5, color)


def draw_keys(canvas, message: str, color=MINT) -> None:
    y = 724
    message_line(canvas, message, color)
    for row, keys in enumerate(KEYS):
        x, step = 16, (WIDTH - 32) // len(keys)
        for key, text in keys:
            label(canvas, key, x, y + 42 + 40 * row, 0.46, MINT)
            label(canvas, text, x, y + 58 + 40 * row, 0.4, MUTED)
            x += step


def compose(
    view: View,
    options: Options,
    stats: dict,
    system,
    where="",
    message="",
    color=MINT,
    replay=False,
) -> tuple[np.ndarray, Placed | None]:
    """The complete window. Returns the canvas and the place of the live view."""
    canvas = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
    draw_header(canvas, view, where, replay)
    placed = draw_live(canvas, view, options)
    draw_board(canvas, view, options)
    draw_status(canvas, view, options)
    draw_info(canvas, view, options, stats, system)
    draw_keys(canvas, message, color)
    return canvas, placed


def square_under(view: View, placed: Placed | None, x: int, y: int) -> str | None:
    """Name of the square below a click in either board."""
    squares = view.state.squares
    if not squares:
        return None
    left, top, size, _ = BOARD
    if left <= x < left + size and top <= y < top + size:
        unit = size // 8
        row, col = min(7, (y - top) // unit), min(7, (x - left) // unit)
        return squares[8 * row + col].square
    at = placed.to_frame(x, y) if placed else None
    if at is None:
        return None
    for s in squares:
        u, v, w, h = s.box
        if u <= at[0] < u + w and v <= at[1] < v + h:
            return s.square
    return None
