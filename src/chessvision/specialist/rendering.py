"""Planned training positions drawn with pieces cut from reviewed boards.

Drawn boards are never real screenshots. They live in their own folder, carry
the status "rendered" and may only enter the training split.
"""

from collections import Counter
from hashlib import sha256

import cv2
import numpy as np

from chessvision import __version__
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.deduplication import fingerprint
from chessvision.visualization.render import label

from . import squares as px
from .positions import plan
from .store import Store, encoded, frozen_write, now

MAX_ERROR = 1.0


class Theme:
    """Mattes and flat colors of one board size, all measured, none invented."""

    def __init__(self, store: Store):
        rows = store.boards("training")
        if not rows:
            raise ValueError("No accepted training board to cut pieces from")
        sizes = Counter(tuple(r["board_size"]) for r in rows)
        self.size = sizes.most_common(1)[0][0]
        self.rows = [r for r in rows if tuple(r["board_size"]) == self.size]
        self.crops = {r["id"]: store.crop(r) for r in self.rows}
        pieces, empty, marked = [], {}, {}
        for r in self.rows:
            cells = px.cut(self.crops[r["id"]], (0, 0, *self.size), r["orientation"])
            for s, name in zip(cells, r["labels"], strict=True):
                shade, color = px.tone(s.algebraic), px.background(s.image)
                if s.algebraic in r["highlighted"]:
                    marked.setdefault(shade, []).append(color)
                    continue
                pieces.append((name, shade, s.image))
                if name == "empty":
                    empty.setdefault(shade, []).append(color)
        self.mattes = px.mattes(pieces)
        self.colors = {k: np.median(v, 0) for k, v in empty.items()}
        self.marks = {k: np.median(v, 0) for k, v in marked.items()}
        absent = [c.name for c in CLASSES[1:] if c.name not in self.mattes]
        if absent or len(self.colors) < 2:
            raise ValueError(f"Not visible on both square colors: {', '.join(absent)}")

    def draw(self, labels, orientation: str, highlighted=()) -> np.ndarray:
        """BGR board without frame, in the pixel size of the real boards."""
        blank = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        for s, name in zip(
            px.cut(blank, (0, 0, *self.size), orientation), labels, strict=True
        ):
            shade = px.tone(s.algebraic)
            table = self.marks if s.algebraic in highlighted else self.colors
            if shade not in table:
                raise ValueError(f"No measured highlight color on {shade} squares")
            x, y, w, h = s.board_box
            tile = np.empty((h, w, 3), np.uint8)
            tile[:] = table[shade].round()
            if name != "empty":
                rgba = self.mattes[name]
                if rgba.shape[:2] != (h, w):
                    rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
                tile = px.place(rgba, table[shade])
            blank[y : y + h, x : x + w] = tile
        return blank

    def fidelity(self) -> list[dict]:
        """Redraw every real board and measure the pixel difference."""
        found = []
        for r in self.rows:
            again = self.draw(r["labels"], r["orientation"], r["highlighted"])
            gap = np.abs(again.astype(np.int16) - self.crops[r["id"]])
            found.append(
                dict(
                    board=r["id"],
                    mean_error=round(float(gap.mean()), 4),
                    share_above_10=round(float((gap.max(2) > 10).mean()), 6),
                )
            )
        return found


def sheet(store: Store, rows: list[dict], size=240, columns=6) -> np.ndarray:
    tiles = []
    for r in rows:
        tile = np.full((size + 28, size + 8, 3), 255, np.uint8)
        view = cv2.resize(store.crop(r), (size, size), interpolation=cv2.INTER_AREA)
        tile[24 : 24 + size, 4 : 4 + size] = view
        label(tile, r["id"], 6, 17, 0.45, (20, 20, 20))
        tiles.append(tile)
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % columns)
    parts = [tiles[i : i + columns] for i in range(0, len(tiles), columns)]
    return np.vstack([np.hstack(p) for p in parts])


def render(store: Store) -> dict:
    """Draw every planned training position that has no board yet."""
    state = store.validate()
    if not state["valid"]:
        raise ValueError("Collection is not valid. Run validate first")
    theme = Theme(store)
    check = theme.fidelity()
    if max(c["mean_error"] for c in check) > MAX_ERROR:
        raise ValueError(f"Drawn boards differ from the real ones: {check}")
    taken = {r["position_id"] for r in store.boards()}
    known = store.rendered(everything=True)
    taken |= {r["position_id"] for r in known}
    new, waiting = [], []
    for p in plan():
        if p["purpose"] != "training" or p["position_id"] in taken:
            continue
        tones = {px.tone(name) for name in p["highlighted"]}
        if not tones <= set(theme.marks):
            waiting.append(p["id"])
            continue
        placement = p["fen"].split()[0]
        labels = px.board_labels(placement, p["orientation"])
        image = theme.draw(labels, p["orientation"], p["highlighted"])
        data, identifier = encoded(image), f"drawn_{p['id']}"
        path = f"rendered_boards/{identifier}.png"
        frozen_write(store.root / path, data)
        new.append(
            dict(
                id=identifier,
                revision=1,
                status="rendered",
                origin="rendered",
                purpose="training",
                session="rendered",
                category=p["category"],
                fen=p["fen"],
                placement=placement,
                position_id=p["position_id"],
                game_id=p["game_id"],
                orientation=p["orientation"],
                labels=labels,
                highlighted=p["highlighted"],
                board_size=list(theme.size),
                board_path=path,
                raw_sha256=sha256(data).hexdigest(),
                board_fingerprint=fingerprint(image),
                sources=[f"{r['id']}_r{r['revision']}" for r in theme.rows],
                created_at=now(),
                chessvision=__version__,
            )
        )
    if new:
        io.write_rows(store.rendered_log, known + new)
    rows = store.rendered()
    if rows:
        io.save_image(
            store.root / "previews" / "rendered_boards.png", sheet(store, rows)
        )
    result = dict(
        drawn_now=len(new),
        drawn_total=len(rows),
        waiting_for_highlight_color=waiting,
        fidelity=check,
        board_size=list(theme.size),
    )
    io.write(store.root / "reports" / "rendering.json", result)
    return result
