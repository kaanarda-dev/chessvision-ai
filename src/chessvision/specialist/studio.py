"""ChessVision AI - Specialist Dataset Studio.

Opens in ready state with capture off. A picture is taken only by a key press.
It never clicks, types or moves anything outside its own window.
"""

import getpass
import unicodedata
from hashlib import sha256

import chess
import cv2
import numpy as np

from chessvision.capture.monitor_manager import Region
from chessvision.capture.screen_capture import CaptureError
from chessvision.dataset.classes import CLASSES, category
from chessvision.dataset.position_generator import digest
from chessvision.dataset.statistics import panel
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import DetectionConfig
from chessvision.evaluation.board_view import square_at
from chessvision.evaluation.real.annotation import estimate_box, overhang
from chessvision.evaluation.real.importer import read_image
from chessvision.evaluation.real.views import drawn
from chessvision.visualization.render import INK, MINT, MUTED, PANEL, WHITE, label
from chessvision.visualization.selection import Selection

from . import squares as px
from .coverage import next_planned, progress
from .positions import game_key, legal, position_at, read_pgn
from .reference import default_reference
from .settings import CATEGORIES
from .store import Store, categorize

TITLE = "ChessVision AI - Specialist Dataset Studio"
WIDTH, HEIGHT = 1240, 780
VIEW = (12, 44, 700, 660)
RIGHT = 730
# A few warnings can be false alarms. More mean another position.
MOST_FLAGS = 3
YELLOW, RED = (60, 210, 250), (80, 80, 240)
KEYS = {
    13: "enter",
    10: "enter",
    27: "escape",
    9: "tab",
    32: "space",
    127: "delete",
    3014656: "delete",
    2424832: "left",
    2490368: "up",
    2555904: "right",
    2621440: "down",
}
HELP = (
    "SPACE capture  R region  L load  F FEN  P PGN  T next planned  S start"
    "  O flip  G grid  C category",
    "V verify  ENTER accept  DEL reject  U undo  TAB edit labels  B boundary"
    "  M draw box  I browse  E export  Q Q quit",
)


def plain(text: str) -> str:
    """OpenCV fonts are ASCII only."""
    text = text.replace("ı", "i").replace("İ", "I")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def key_name(code: int) -> str:
    """Special key name or the typed character. Turkish dotless i counts as i."""
    if code in KEYS:
        return KEYS[code]
    if code in (0xFD, 0x131):
        return "i"
    if code in (0xDD, 0x130):
        return "I"
    return chr(code) if 0 <= code < 256 else ""


class Studio:
    """All state and decisions. Desktop and dialogs are passed in for tests."""

    def __init__(self, store: Store, session: dict, desktop, dialogs, reviewer=None):
        self.store, self.session = store, session
        self.desktop, self.dialogs = desktop, dialogs
        self.reviewer = reviewer or getpass.getuser()
        self.window = None
        self.mode, self.grid, self.selected = "main", True, None
        self.selection: Selection | None = None
        self.pgn: dict | None = None
        self.planned: dict | None = None
        self.message = "READY. Capture is off. Press SPACE or L."
        self.browsing = 0
        self.quitting = False
        self.orientation = "white"
        self.board: chess.Board | None = None
        self.game_id: str | None = None
        self.replaces: str | None = None
        self.stats = progress(store)
        self.clear()

    # Preview

    def clear(self) -> None:
        self.image = self.raw = self.box = self.source = None
        self.origin, self.category = "image", None
        self.replaces = None
        self.cells: list = []
        self.highlighted: list[str] = []
        self.flags: dict[str, str] = {}
        self.reset_review()

    def reset_review(self) -> None:
        """Any change of picture, box, FEN or side needs a new review."""
        self.reviewed = 0

    def show(self, image: np.ndarray, raw: bytes | None, origin: str) -> None:
        self.clear()
        self.image, self.raw, self.origin = image, raw, origin
        self.find_box("detector")

    def find_box(self, source: str) -> None:
        """Detector, grid fit or the full image. The picture is not changed."""
        height, width = self.image.shape[:2]
        box, note = None, ""
        if source == "detector":
            found = BoardDetector(DetectionConfig()).detect(self.image)
            box = found.bounding_box
            if box is None:
                source, note = "grid fit", "Detector found no board. "
        if source == "grid fit" and box is None:
            box, _ = estimate_box(self.image, 8)
            if any(overhang(box, width, height)):
                source, box = "full image", None
                note += "Grid fit leaves the image. "
        if box is None:
            box, source = (0, 0, width, height), "full image"
        self.set_box([int(v) for v in box], source)
        self.message = f"{note}Boundary: {source}. Check the grid, then press V."

    def set_box(self, box: list[int], source: str) -> None:
        self.box, self.source = box, source
        self.refresh()

    def refresh(self) -> None:
        """Recompute squares, highlights and warnings after a change."""
        self.reset_review()
        self.cells, self.highlighted, self.flags = [], [], {}
        if self.image is None or min(self.box[2:]) < 64:
            return
        height, width = self.image.shape[:2]
        if any(overhang(self.box, width, height)):
            return
        self.cells = px.cut(self.image, self.box, self.orientation)
        self.highlighted = px.highlighted(self.cells)
        if self.board:
            self.flags = px.suspicious(self.cells, self.labels)

    @property
    def labels(self) -> list[str]:
        placement = self.board.board_fen() if self.board else "8/8/8/8/8/8/8/8"
        return px.board_labels(placement, self.orientation)

    def set_position(self, board: chess.Board, game_id=None) -> None:
        self.board, self.game_id = board, game_id or game_key(board)
        self.category = None
        self.refresh()

    # Actions

    def capture(self) -> None:
        if self.desktop is None:
            raise ValueError("Capture is not available. Use L to load an image")
        if self.desktop.region is None:
            return self.select_region()
        if self.window and self.desktop.covered(self.window()):
            raise ValueError("The Studio window covers the region. Move it away")
        image = self.desktop.take()
        self.show(image, None, "capture")

    def select_region(self) -> None:
        """One frozen picture. The user draws around the board on it."""
        if self.desktop is None:
            raise ValueError("Capture is not available. Use L to load an image")
        frame = self.desktop.whole()
        _, _, w, h = VIEW
        scale = min(w / frame.shape[1], h / frame.shape[0])
        small = cv2.resize(
            frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        self.selection = Selection(small, self.desktop.monitor.bounds)
        self.mode = "region"
        self.message = "Drag around the board with a small margin. ESC cancels."

    def load(self) -> None:
        path = self.dialogs.file(
            "Load screenshot", [("Images", "*.png *.jpg *.bmp")], default_reference()
        )
        if path:
            self.show(read_image(path), path.read_bytes(), f"file:{path.name}")

    def enter_fen(self) -> None:
        initial = self.board.fen() if self.board else ""
        text = self.dialogs.text("FEN", "Complete FEN with six fields:", initial)
        if text:
            self.set_position(legal(text))
            self.planned = self.pgn = None
            self.message = "FEN is legal. Compare it with the picture."

    def open_pgn(self) -> None:
        path = self.dialogs.file("Open PGN", [("PGN", "*.pgn")], self.store.root)
        if not path:
            return
        games = read_pgn(path)
        number = 1
        if len(games) > 1:
            number = self.dialogs.number(
                "Game", f"Game number (1 to {len(games)})", 1, len(games)
            )
            if not number:
                return
        self.pgn = games[number - 1] | dict(number=number)
        self.pgn["ply"] = len(self.pgn["moves"])
        self.planned = None
        self.step(0)

    def step(self, change: int) -> None:
        """Move inside the loaded PGN game."""
        total = len(self.pgn["moves"])
        self.pgn["ply"] = max(0, min(total, self.pgn["ply"] + change))
        board = position_at(self.pgn, self.pgn["ply"])
        self.set_position(board, self.pgn["game_id"])
        self.message = (
            f"PGN game {self.pgn['number']}, ply {self.pgn['ply']} of {total}. "
            ", and . step through it"
        )

    def next_position(self) -> None:
        after = self.planned["id"] if self.planned else None
        row = next_planned(self.store, self.session["purpose"], after)
        if row is None:
            self.message = "Every planned position of this purpose is collected"
            return
        self.pgn, self.orientation = None, row["orientation"]
        self.set_position(legal(row["fen"]), row["game_id"])
        self.planned = row
        copied = self.dialogs.copy(row["fen"])
        marks = " ".join(row["highlighted"])
        self.message = (
            f"{row['id']} {plain(row['name'])}, {row['orientation']} bottom"
            + (f", mark {marks}" if marks else "")
            + (". FEN copied" if copied else "")
        )

    def ready(self) -> None:
        if self.image is None:
            raise ValueError("No picture yet. Press SPACE or L")
        if self.board is None:
            raise ValueError("No position yet. Press F, P, S or T")
        if not self.cells:
            raise ValueError("The boundary is not usable. Press B or M")

    def verify(self) -> None:
        self.ready()
        if self.reviewed == 0:
            self.reviewed = 1
            self.message = "Compare all 64 labels with the picture, then press V again."
            if self.flags:
                first = next(iter(self.flags))
                names = [s.algebraic for s in self.cells]
                self.selected = names.index(first)
                self.message = (
                    f"{len(self.flags)} squares look wrong (red). Correct them, or "
                    "press V twice to confirm."
                )
        elif self.reviewed == 1 and self.flags:
            self.reviewed = 2
            self.message = "Red squares are still open. V confirms them as correct."
        else:
            self.reviewed = 3
            self.message = "Verified. ENTER accepts this board."

    def accept(self) -> None:
        self.ready()
        if self.reviewed != 3:
            raise ValueError("Review the labels with V before accepting")
        if len(self.flags) > MOST_FLAGS:
            raise ValueError(
                f"{len(self.flags)} red squares: picture and position differ. "
                "Use T or F to choose the position in the picture"
            )
        x, y, w, h = self.box
        height, width = self.image.shape[:2]
        if self.origin == "capture" and min(x, y, width - x - w, height - y - h) < 1:
            raise ValueError(
                "The board touches the picture edge and may be cut off. "
                "Press R and leave a small frame on all sides"
            )
        planned = self.planned
        if planned and planned["position_id"] != digest(self.board.board_fen()):
            planned = None
        category_name = self.category
        if category_name is None and planned and planned["category"] in CATEGORIES:
            category_name = planned["category"]
            if category_name == "highlighted" and not self.highlighted:
                raise ValueError("No marked square is visible. C sets another category")
        row = self.store.accept(
            self.image,
            self.box,
            self.board.fen(),
            self.orientation,
            self.session,
            reviewer=self.reviewer,
            raw=self.raw,
            category=category_name,
            game_id=self.game_id,
            origin=self.origin,
            flags=self.flags,
            replaces=self.replaces,
        )
        self.stats = progress(self.store)
        self.clear()
        self.message = f"Accepted {row['id']} revision {row['revision']} as "
        self.message += row["category"]
        if row["notes"]:
            self.message += f". {row['notes'][0]}"

    def reject(self) -> None:
        if self.image is None:
            raise ValueError("There is no preview to reject")
        data = self.raw if self.raw is not None else self.image.tobytes()
        self.store.reject(self.session, sha256(data).hexdigest())
        self.stats = progress(self.store)
        self.clear()
        self.message = "Preview rejected. Nothing was stored."

    def undo(self) -> None:
        row = self.store.undo(self.session)
        self.stats = progress(self.store)
        self.message = (
            f"Withdrew {row['id']} revision {row['revision']}. Its files are kept"
            if row
            else "Nothing to undo in this session"
        )

    def next_category(self) -> None:
        self.ready()
        now = self.category or categorize(
            self.board, self.orientation, self.highlighted
        )
        self.category = CATEGORIES[(CATEGORIES.index(now) + 1) % len(CATEGORIES)]
        self.message = f"Category: {self.category}"

    def edit(self, key: str) -> None:
        """Type a FEN letter on the selected square. The FEN follows."""
        if key in ("tab", "escape", "enter"):
            self.mode = "main"
            self.message = "Label editing finished. Review with V."
            return
        if key in ("left", "right", "up", "down"):
            now = self.selected or 0
            step = dict(left=-1, right=1, up=-8, down=8)[key]
            self.selected = (now + step) % 64
            return
        if self.selected is None or key not in (".", *"PNBRQKpnbrqk"):
            self.message = "Click a square, then type PNBRQK, pnbrqk or . for empty"
            return
        board = self.board.copy(stack=False)
        square = square_at(self.selected, self.orientation)
        piece = None if key == "." else chess.Piece.from_symbol(key)
        board.set_piece_at(square, piece)
        board.castling_rights = board.clean_castling_rights()
        board.ep_square = None
        self.planned = self.pgn = None
        self.set_position(board)
        ok = "legal" if board.is_valid() else "NOT legal yet"
        self.message = f"{chess.square_name(square)} changed. Position is {ok}."

    # Browsing accepted boards

    def browse(self, key: str) -> None:
        rows = self.store.boards()
        if key in ("i", "escape") or not rows:
            self.mode = "main"
            self.clear()
            self.message = "Back to collection" if rows else "No accepted board yet"
            return
        self.browsing = (
            self.browsing + dict(right=1, n=1, left=-1, a=-1).get(key, 0)
        ) % len(rows)
        row = rows[self.browsing]
        path = self.store.root / row["raw_path"]
        self.clear()
        self.image, self.raw = read_image(path), path.read_bytes()
        self.origin, self.orientation = row["origin"], row["orientation"]
        self.set_box(row["box"], "accepted")
        self.set_position(legal(row["fen"]), row["game_id"])
        self.planned = self.pgn = None
        self.category = row["category"]
        self.message = (
            f"{row['id']} r{row['revision']} ({row['purpose']}, {row['category']}) "
            f"{self.browsing + 1}/{len(rows)}. Arrows browse, K corrects, I returns"
        )
        if key == "k":
            if row["purpose"] != self.session["purpose"]:
                raise ValueError(f"Open a {row['purpose']} session to correct this")
            self.mode, self.replaces = "main", row["id"]
            self.message = f"Correcting {row['id']}. ENTER stores a new revision."

    # Input

    def key(self, key: str) -> bool:
        """False closes the window. Problems become a message, not a crash."""
        try:
            return self._key(key)
        except (ValueError, OSError, CaptureError, cv2.error) as exc:
            self.message = f"NOT DONE: {plain(str(exc))}"
            return True

    def _key(self, key: str) -> bool:
        if self.mode == "edit":
            self.edit(key)
            return True
        low = key.lower()
        if self.mode in ("region", "box"):
            if low == "escape":
                self.mode, self.selection = "main", None
                self.message = "Cancelled"
            return True
        if self.mode == "browse":
            self.browse(low)
            return True
        if low == "escape":
            self.message = "Nothing to cancel. Press Q twice to quit."
            return True
        # One accidental key must not close the window.
        if low == "q":
            if self.quitting:
                return False
            self.quitting = True
            self.message = "Press Q again to quit. Any other key continues."
            return True
        self.quitting = False
        if low in ("left", "right", "up", "down") and self.box:
            dx, dy = dict(left=(-1, 0), right=(1, 0), up=(0, -1), down=(0, 1))[low]
            x, y, w, h = self.box
            self.set_box([x + dx, y + dy, w, h], "manual")
            self.message = f"Boundary {self.box}"
        elif low in ("+", "-") and self.box:
            change = 1 if low == "+" else -1
            x, y, w, h = self.box
            self.set_box([x, y, w + change, h + change], "manual")
            self.message = f"Boundary {self.box}"
        elif low in (",", ".") and self.pgn:
            self.step(-1 if low == "," else 1)
        elif low == "g":
            self.grid = not self.grid
        elif low == "o":
            self.orientation = "black" if self.orientation == "white" else "white"
            self.refresh()
            self.message = f"{self.orientation.title()} at the bottom"
        elif low == "s":
            self.pgn = self.planned = None
            self.set_position(chess.Board())
            self.message = "Start position"
        elif low == "tab":
            self.ready()
            self.mode = "edit"
            self.message = "EDIT: click a square and type its FEN letter. TAB ends"
        elif low == "b":
            if self.image is None:
                raise ValueError("No picture yet")
            order = ("detector", "grid fit", "full image")
            now = order.index(self.source) if self.source in order else -1
            self.find_box(order[(now + 1) % 3])
        elif low == "m":
            if self.image is None:
                raise ValueError("No picture yet")
            height, width = self.image.shape[:2]
            scale = self.scale()
            small = cv2.resize(self.image, None, fx=scale, fy=scale)
            self.selection = Selection(small, Region(0, 0, width, height))
            self.mode = "box"
            self.message = "Drag from corner to corner of the board. ESC cancels"
        elif low == "i":
            self.mode = "browse"
            self.browse("")
        elif low == "e":
            from .export import export

            done = export(self.store)
            state = "ready" if done["training_ready"] else "not ready for training"
            self.message = f"Exported {done['version']}: {state}"
        else:
            action = dict(
                space=self.capture,
                r=self.select_region,
                l=self.load,
                f=self.enter_fen,
                p=self.open_pgn,
                t=self.next_position,
                v=self.verify,
                enter=self.accept,
                delete=self.reject,
                u=self.undo,
                c=self.next_category,
            ).get(low)
            if action:
                action()
        return True

    def mouse(self, event: int, x: int, y: int) -> bool:
        """True when the window needs a new picture."""
        a, b = x - VIEW[0], y - VIEW[1]
        if self.mode in ("region", "box") and self.selection:
            before = self.selection.cursor
            self.selection.mouse(event, a, b, 0, None)
            found = self.selection.result
            if found:
                mode, self.mode, self.selection = self.mode, "main", None
                try:
                    if mode == "region":
                        self.desktop.choose(found)
                        self.message = (
                            f"Region {found.width}x{found.height} saved. "
                            "SPACE takes a picture."
                        )
                        a, b = sorted((found.width, found.height))
                        if b > 1.15 * a:
                            self.message = (
                                f"Region {found.width}x{found.height} is not square. "
                                "Press R and draw around the whole board."
                            )
                    else:
                        side = round((found.width + found.height) / 2)
                        self.set_box([found.left, found.top, side, side], "manual")
                        self.message = "Manual boundary. Arrows move it, + - resize it"
                except (ValueError, OSError) as exc:
                    self.message = f"NOT DONE: {plain(str(exc))}"
                return True
            return self.selection.cursor != before
        if event == cv2.EVENT_LBUTTONDOWN and self.image is not None:
            scale = self.scale()
            for i, s in enumerate(self.cells):
                u, v, w, h = s.frame_box
                if u <= a / scale < u + w and v <= b / scale < v + h:
                    self.selected = i
                    return True
        return False

    # Drawing

    def scale(self) -> float:
        height, width = self.image.shape[:2]
        return min(VIEW[2] / width, VIEW[3] / height, 4.0)

    def picture(self) -> np.ndarray | None:
        """Scaled copy with boundary, grid, coordinates and expected labels."""
        if self.selection:
            return self.selection.render()
        if self.image is None:
            return None
        scale = self.scale()
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        out = cv2.resize(self.image, None, fx=scale, fy=scale, interpolation=method)
        x, y, w, h = (round(v * scale) for v in self.box)
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), YELLOW, 2)
        labels = self.labels
        for i, s in enumerate(self.cells):
            u, v, a, b = (round(n * scale) for n in s.frame_box)
            if self.grid:
                cv2.rectangle(out, (u, v), (u + a, v + b), YELLOW, 1)
                label(out, s.algebraic, u + 3, v + b - 4, 0.33, (30, 30, 30))
            if self.reviewed or self.mode == "edit":
                symbol = category(labels[i]).symbol
                if symbol:
                    cv2.rectangle(out, (u + 2, v + 2), (u + 22, v + 22), INK, -1)
                    color = WHITE if symbol.isupper() else MINT
                    label(out, symbol, u + 6, v + 18, 0.55, color, 2)
                if s.algebraic in self.flags:
                    cv2.rectangle(out, (u + 1, v + 1), (u + a - 2, v + b - 2), RED, 3)
            if i == self.selected:
                cv2.rectangle(out, (u + 3, v + 3), (u + a - 4, v + b - 4), MINT, 2)
        return out

    def draw(self) -> np.ndarray:
        out = panel(HEIGHT, WIDTH)
        label(out, "SPECIALIST DATASET STUDIO", 12, 28, 0.62, WHITE, 2)
        state = "CAPTURE OFF" if self.selection is None else "FROZEN PICTURE"
        purpose = self.session["purpose"].upper()
        label(out, f"{state}   /   {purpose} SESSION", 400, 28, 0.45, MINT)
        x, y, w, h = VIEW
        cv2.rectangle(out, (x, y), (x + w, y + h), PANEL, -1)
        view = self.picture()
        if view is None:
            label(out, "READY", x + 270, y + 280, 1.4, WHITE, 3)
            label(out, "SPACE  capture region", x + 235, y + 340, 0.6, MUTED)
            label(out, "L  load a screenshot", x + 235, y + 372, 0.6, MUTED)
            label(out, "T  next planned position", x + 235, y + 404, 0.6, MUTED)
        else:
            view = view[:h, :w]
            out[y : y + view.shape[0], x : x + view.shape[1]] = view
        self._draw_position(out)
        self._draw_coverage(out)
        color = RED if self.message.startswith("NOT DONE") else MINT
        label(out, self.message[:128], 12, 728, 0.5, color)
        for i, line in enumerate(HELP):
            label(out, line, 12, 750 + 20 * i, 0.4, MUTED)
        return out

    def _draw_position(self, out) -> None:
        """Expected board, facts and the selected square."""
        names = {None: 0} | {c.symbol: c.id for c in CLASSES}
        size = 192
        if self.board:
            ids = np.array([names[category(k).symbol] for k in self.labels])
            row = dict(orientation=self.orientation)
            board = cv2.resize(
                drawn(ids, row, 256), (size, size), interpolation=cv2.INTER_AREA
            )
            out[44 : 44 + size, RIGHT : RIGHT + size] = board
        else:
            cv2.rectangle(out, (RIGHT, 44), (RIGHT + size, 44 + size), PANEL, -1)
            label(out, "No position", RIGHT + 48, 144, 0.5, MUTED)
        at = RIGHT + size + 14
        states = ("not reviewed", "reviewing", "open warnings", "VERIFIED")
        size_text = "-"
        if self.image is not None:
            height, width = self.image.shape[:2]
            size_text = f"{width}x{height}, board {self.box[2]}x{self.box[3]}"
        kind = self.category
        if not kind and self.planned and self.planned["category"] in CATEGORIES:
            kind = self.planned["category"]
        if not kind and self.board:
            kind = categorize(self.board, self.orientation, self.highlighted)
        lines = (
            ("Image", size_text),
            ("Boundary", self.source or "-"),
            ("Side", f"{self.orientation} bottom"),
            ("Category", kind or "-"),
            ("Marked", " ".join(self.highlighted)[:24] or "-"),
            ("Warnings", str(len(self.flags))),
            ("Review", states[self.reviewed]),
        )
        for i, (name, value) in enumerate(lines):
            label(out, name, at, 60 + 21 * i, 0.4, MUTED)
            label(out, value, at + 68, 60 + 21 * i, 0.42)
        if self.selected is not None and self.cells:
            s = self.cells[self.selected]
            tile = cv2.resize(s.image, (72, 72), interpolation=cv2.INTER_NEAREST)
            out[190:262, WIDTH - 86 : WIDTH - 14] = tile
            label(out, f"{s.algebraic} {self.labels[self.selected]}", at, 222, 0.45)
            note = self.flags.get(s.algebraic, f"{s.width}x{s.height} px")
            label(out, note, at, 242, 0.4, MUTED)
        fen = self.board.fen() if self.board else "-"
        for i in range(0, len(fen), 66):
            label(out, fen[i : i + 66], RIGHT, 280 + i // 66 * 17, 0.4, WHITE)

    def _draw_coverage(self, out) -> None:
        """Checklist, class table and what is still missing."""
        s, y = self.stats, 322
        label(out, "CHECKLIST", RIGHT, y, 0.45, MINT)
        items = [*s["targets"].items(), ("final", s["final"])]
        for i, (name, v) in enumerate(items):
            left, top = RIGHT + i % 3 * 168, y + 20 + i // 3 * 19
            done = v["done"] >= v["target"]
            text = f"{name} {v['done']}/{v['target']}"
            label(out, text, left, top, 0.4, MINT if done else WHITE)
        y = 412
        label(out, "CLASS", RIGHT, y, 0.4, MINT)
        columns = ("light", "dark", "marked", "unique")
        for i, name in enumerate(columns):
            label(out, name, RIGHT + 130 + i * 62, y, 0.38, MINT)
        for n, c in enumerate(CLASSES):
            v = s["coverage"][c.name]
            top = y + 18 + 17 * n
            label(out, c.name, RIGHT, top, 0.4, WHITE)
            values = (
                v["positions_light"],
                v["positions_dark"],
                v["highlighted"],
                s["unique_per_class"][c.name],
            )
            for i, value in enumerate(values):
                color = WHITE if value else RED
                label(out, str(value), RIGHT + 130 + i * 62, top, 0.4, color)
        at = RIGHT + 390
        lines = (
            f"boards {s['boards']}",
            f"drawn {s['drawn']}",
            f"positions {s['positions']}",
            f"sizes {len(s['sizes'])}",
            f"sessions {s['sessions']}",
            f"rejected {s['rejected']}",
            f"missing {len(s['missing'])}",
        )
        for i, line in enumerate(lines):
            label(out, line, at, y + 18 + 19 * i, 0.4, WHITE)
        gap = s["missing"][0] if s["missing"] else "nothing missing"
        label(out, f"Next gap: {gap}", RIGHT, 664, 0.42, YELLOW)


def loop(studio: Studio) -> None:
    changed = [True]

    def mouse(event, x, y, _flags, _data):
        changed[0] = studio.mouse(event, x, y) or changed[0]

    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(TITLE, mouse)
        studio.window = lambda: cv2.getWindowImageRect(TITLE)
        while True:
            if changed[0]:
                cv2.imshow(TITLE, studio.draw())
                changed[0] = False
            code = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code != -1:
                changed[0] = True
                if not studio.key(key_name(code)):
                    break
    finally:
        cv2.destroyAllWindows()


def run(store: Store, *, purpose="training", monitor=1, browse=False) -> None:
    """Open the window. No picture is taken here."""
    from .desktop import Desktop
    from .dialogs import Dialogs

    store.prepare()
    desktop, note = None, ""
    try:
        desktop = Desktop(monitor, store.root / "sessions" / "region.json")
    except (ValueError, OSError, CaptureError) as exc:
        note = f"NOT DONE: capture unavailable, {plain(str(exc))}"
    session = store.open_session(purpose)
    studio = Studio(store, session, desktop, Dialogs())
    if browse:
        studio.key("i")
    studio.message = note or studio.message
    loop(studio)
