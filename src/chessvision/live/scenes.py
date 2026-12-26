"""Drawn screens with known content for robustness and replay measurements."""

from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.evaluation.board_view import square_at
from chessvision.specialist.squares import board_labels, place, tone

CURSOR = np.array(
    [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)], np.float32
)
CHECK = (70, 70, 230)  # BGR of a red warning square.


@dataclass(frozen=True)
class Badge:
    """An original overlay shape. Center and radius are in squares."""

    col: float
    row: float
    radius: float = 0.2
    color: tuple[int, int, int] = (60, 50, 215)  # BGR
    shape: str = "disc"  # disc, crown, box or ring

    def draw(self, image: np.ndarray) -> None:
        unit = image.shape[1] / 8
        x, y, r = (round(v * unit) for v in (self.col, self.row, self.radius))
        line = max(1, r // 5)
        if self.shape == "ring":
            cv2.circle(image, (x, y), r, self.color, max(2, r // 4), cv2.LINE_AA)
            return
        if self.shape == "box":
            cv2.rectangle(image, (x - r, y - r), (x + r, y + r), self.color, -1)
        else:
            cv2.circle(image, (x, y), r, self.color, -1, cv2.LINE_AA)
        h = r // 2
        if self.shape == "crown":
            points = [(-h, h), (-h, -h), (-h // 2, 0), (0, -h), (h // 2, 0), (h, -h)]
            points = np.array([*points, (h, h)]) + (x, y)
            cv2.fillPoly(image, [points.astype(np.int32)], (255,) * 3, cv2.LINE_AA)
        else:
            cv2.line(image, (x - h, y - h), (x + h, y + h), (255,) * 3, line)
            cv2.line(image, (x - h, y + h), (x + h, y - h), (255,) * 3, line)


@dataclass(frozen=True)
class Scene:
    """One picture of a board inside a larger window."""

    fen: str = chess.STARTING_BOARD_FEN
    size: int = 640
    at: tuple[int, int] = (120, 60)
    canvas: tuple[int, int] = (1280, 1000)
    orientation: str = "white"
    marked: tuple[str, ...] = ()
    check: str | None = None
    hidden: tuple[str, ...] = ()
    floating: tuple[tuple[str, float, float], ...] = ()  # piece, column, row
    cursor: tuple[float, float] | None = None
    dots: tuple[str, ...] = ()
    cover: tuple[float, float, float, float] | None = None  # x, y, w, h in squares
    badges: tuple["Badge", ...] = ()
    board: bool = True
    zoom: str | None = None  # Interpolation from a 744 px board, None is native.
    seed: int = 1

    @property
    def labels(self) -> list[str]:
        return board_labels(self.fen, self.orientation)

    @property
    def visible(self) -> list[str]:
        """What a person would read without the hidden and floating pieces."""
        names = [chess.square_name(square_at(i, self.orientation)) for i in range(64)]
        return [
            "empty" if n in self.hidden else c
            for n, c in zip(names, self.labels, strict=True)
        ]

    @property
    def box(self) -> tuple[int, int, int, int] | None:
        return (*self.at, self.size, self.size) if self.board else None


@dataclass
class Painter:
    """Mattes (BGR + alpha) and flat colors. Never writes to its sources."""

    mattes: dict[str, np.ndarray]
    colors: dict[str, np.ndarray]
    marks: dict[str, np.ndarray]
    coordinates: bool = True
    _tiles: dict = field(default_factory=dict)

    @classmethod
    def from_theme(cls, store) -> "Painter":
        from chessvision.specialist.rendering import Theme

        theme = Theme(store)
        return cls(theme.mattes, theme.colors, theme.marks)

    @classmethod
    def from_artwork(cls, theme="garden", style="regent", unit=80) -> "Painter":
        """Project artwork only, for automated tests."""
        from chessvision.dataset.piece_assets import scaled
        from chessvision.dataset.themes import THEMES

        mattes, inner = {}, round(unit * 0.86)
        for c in CLASSES[1:]:
            sprite = scaled(c.symbol, style, inner).astype(np.float32)
            alpha = sprite[:, :, 3:]
            sprite[:, :, :3] = np.where(
                alpha > 0, sprite[:, :, :3] * 255 / np.maximum(alpha, 1), 0
            ).clip(0, 255)
            full = np.zeros((unit, unit, 4), np.uint8)
            a = (unit - inner) // 2
            full[a : a + inner, a : a + inner] = sprite.round()
            mattes[c.name] = full
        light, dark = (np.array(c, np.float64) for c in THEMES[theme][:2])
        yellow = np.array((80, 235, 245.0))
        marks = dict(light=(light + yellow) / 2, dark=(dark + yellow) / 2)
        return cls(mattes, dict(light=light, dark=dark), marks)

    def _tile(self, name: str, color, w: int, h: int) -> np.ndarray:
        key = name, tuple(np.asarray(color).round()), w, h
        if key not in self._tiles:
            flat = np.empty((h, w, 3), np.uint8)
            flat[:] = np.asarray(color).round()
            if name != "empty":
                rgba = self._scaled(name, w, h)
                flat = place(rgba, np.asarray(color))
            self._tiles[key] = flat
        return self._tiles[key]

    def _scaled(self, name: str, w: int, h: int) -> np.ndarray:
        rgba = self.mattes[name]
        if rgba.shape[:2] == (h, w):
            return rgba
        # Premultiplied, so transparent pixels cannot bleed into the outline.
        x = rgba.astype(np.float32)
        x[:, :, :3] *= x[:, :, 3:] / 255
        method = cv2.INTER_AREA if w < rgba.shape[1] else cv2.INTER_CUBIC
        x = cv2.resize(x, (w, h), interpolation=method).clip(0, 255)
        x[:, :, :3] = np.where(
            x[:, :, 3:] > 0, x[:, :, :3] * 255 / np.maximum(x[:, :, 3:], 1), 0
        )
        return x.clip(0, 255).round().astype(np.uint8)

    def board(self, scene: Scene, size: int) -> np.ndarray:
        out = np.zeros((size, size, 3), np.uint8)
        edges = [round(i * size / 8) for i in range(9)]
        for i, name in enumerate(scene.visible):
            r, c = divmod(i, 8)
            square = chess.square_name(square_at(i, scene.orientation))
            shade = tone(square)
            color = (self.marks if square in scene.marked else self.colors)[shade]
            if square == scene.check:
                color = CHECK
            y, y1, x, x1 = edges[r], edges[r + 1], edges[c], edges[c + 1]
            out[y:y1, x:x1] = self._tile(name, color, x1 - x, y1 - y)
            text = self.colors["dark" if shade == "light" else "light"]
            text = tuple(float(v) for v in text)
            unit = x1 - x
            if self.coordinates and c == 0:
                at = (x + round(unit * 0.05), y + round(unit * 0.2))
                cv2.putText(out, square[1], at, 0, unit / 190, text, 1, cv2.LINE_AA)
            if self.coordinates and r == 7:
                at = (x + round(unit * 0.84), y1 - round(unit * 0.07))
                cv2.putText(out, square[0], at, 0, unit / 190, text, 1, cv2.LINE_AA)
            if square in scene.dots:
                middle = ((x + x1) // 2, (y + y1) // 2)
                dot = tuple(0.86 * float(v) for v in color)
                cv2.circle(out, middle, round(unit / 6), dot, -1, cv2.LINE_AA)
        unit = round(size / 8)
        for name, col, row in scene.floating:
            rgba = self._scaled(name, unit, unit)
            x, y = round((col + 0.5) * unit - unit / 2), round(row * unit)
            self._blend(out, rgba, x, y)
        if scene.cover:
            x, y, w, h = (round(v * size / 8) for v in scene.cover)
            cv2.rectangle(out, (x, y), (x + w, y + h), (52, 58, 64), -1)
            cv2.putText(out, "Message", (x + 12, y + 28), 0, 0.6, (220,) * 3, 1)
        for badge in scene.badges:
            badge.draw(out)
        if scene.cursor:
            points = CURSOR * max(1.0, size / 640) + np.array(scene.cursor) * size / 8
            points = points.round().astype(np.int32)
            cv2.fillPoly(out, [points], (255, 255, 255), cv2.LINE_AA)
            cv2.polylines(out, [points], True, (0, 0, 0), 1, cv2.LINE_AA)
        return out

    @staticmethod
    def _blend(out, rgba, x, y) -> None:
        h, w = rgba.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(out.shape[1], x + w), min(out.shape[0], y + h)
        if x0 >= x1 or y0 >= y1:
            return
        part = rgba[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)
        alpha = part[:, :, 3:] / 255
        area = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = (part[:, :, :3] * alpha + area * (1 - alpha)).round()

    def draw(self, scene: Scene) -> np.ndarray:
        """BGR screen with neutral panels around the board."""
        w, h = scene.canvas
        out = np.full((h, w, 3), (38, 43, 48), np.uint8)
        rng = np.random.default_rng(scene.seed)
        x, y = scene.at
        for i in range(6):
            top = 20 + i * h // 7
            shade = int(rng.integers(50, 75))
            left = min(w - 1, x + scene.size + 24)
            cv2.rectangle(out, (left, top), (w - 12, top + h // 9), (shade,) * 3, -1)
            cv2.putText(out, f"Panel {i}", (left + 12, top + 28), 0, 0.6, (200,) * 3, 1)
        if not scene.board:
            return out
        if scene.zoom:
            method = dict(
                linear=cv2.INTER_LINEAR, cubic=cv2.INTER_CUBIC, area=cv2.INTER_AREA
            )[scene.zoom]
            image = cv2.resize(
                self.board(scene, 744), (scene.size, scene.size), interpolation=method
            )
        else:
            image = self.board(scene, scene.size)
        if y + scene.size > h or x + scene.size > w or min(x, y) < 0:
            raise ValueError("The board does not fit into the screen")
        out[y : y + scene.size, x : x + scene.size] = image
        return out
