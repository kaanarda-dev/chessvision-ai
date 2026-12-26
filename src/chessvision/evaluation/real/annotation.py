"""Reference geometry and labels, reviewed by a person and then frozen."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path

import chess
import cv2
import numpy as np

from chessvision import __version__
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES, category
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.grid_validator import validate_grid
from chessvision.grid.square_processor import batch, process
from chessvision.visualization.render import label

from .importer import read_image

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
AMBIGUOUS = "ambiguous"
CELLS = dict(boards=8, pieces=3, backgrounds=3)
CATEGORIES = dict(
    boards=("full_board",),
    pieces=("valid_2d", "unusual_2d", "cropped", "perspective", "ambiguous"),
    backgrounds=("flat", "wood", "marble", "texture"),
)
STATUSES = ("pending", "accepted", "excluded")
FIELDS = (
    "box",
    "orientation",
    "labels",
    "group",
    "style_id",
    "theme_id",
    "category",
    "status",
    "note",
    "reviewer",
)


def edge_profile(image: np.ndarray, axis: int) -> np.ndarray:
    """Typical color step at every pixel boundary. Uses no detector or network."""
    values = image.astype(np.float32)
    if axis == 0:
        values = values.transpose(1, 0, 2)
    step = np.abs(np.diff(values, axis=1)).sum(2)
    # A square edge crosses most rows. A piece outline crosses only a few.
    return np.concatenate(([0], np.median(step, 0) + 0.25 * step.mean(0), [0]))


def fit_lines(
    profile: np.ndarray, cells: int, pitch: float | None = None
) -> tuple[float, float]:
    """Origin and pitch whose inner grid lines meet the strongest steps."""
    length = len(profile) - 1
    score = np.minimum(profile, np.percentile(profile, 99.5))
    inner = np.arange(1, cells)
    pitches = (
        np.arange(0.93, 1.03, 0.0005) * length / cells
        if pitch is None
        else np.array([float(pitch)])
    )
    origins = np.arange(-0.04 * length, 0.08 * length, 0.25)
    lines = origins[None, :, None] + pitches[:, None, None] * inner
    values = np.interp(lines, np.arange(length + 1), score).sum(2)
    # The outer edge may be cropped by a few pixels, never by a large part.
    ends = origins[None, :] + pitches[:, None] * cells
    values[ends > 1.04 * length] = -1
    i, j = np.unravel_index(int(values.argmax()), values.shape)
    origin, found = float(origins[j]), float(pitches[i])
    peaks = []
    for k in inner:
        center = round(origin + k * found)
        near = np.arange(max(center - 2, 0), min(center + 3, length + 1))
        weight = profile[near] ** 2
        peaks.append((weight * near).sum() / weight.sum() if weight.sum() else center)
    if pitch is not None:
        return float(np.mean(np.array(peaks) - inner * pitch)), float(pitch)
    slope, start = np.polyfit(inner, peaks, 1)
    return float(start), float(slope)


def estimate_box(
    image: np.ndarray, cells: int, pitch: float | None = None
) -> tuple[list[int], dict]:
    """Integer box of the complete grid. Cropped edges lie outside the image."""
    x, sx = fit_lines(edge_profile(image, 1), cells, pitch)
    y, sy = fit_lines(edge_profile(image, 0), cells, pitch)
    box = [round(x), round(y), round(cells * sx), round(cells * sy)]
    return box, dict(
        origin=[round(x, 2), round(y, 2)], pitch=[round(sx, 3), round(sy, 3)]
    )


def overhang(box, width: int, height: int) -> list[int]:
    """Missing pixels at left, top, right and bottom."""
    x, y, w, h = box
    return [max(0, v) for v in (-x, -y, x + w - width, y + h - height)]


def visible(box, width: int, height: int) -> list[int]:
    """Part of the reference box that the screenshot really shows."""
    x, y, w, h = box
    left, top, right, bottom = overhang(box, width, height)
    return [x + left, y + top, w - left - right, h - top - bottom]


def complete(image: np.ndarray, box) -> tuple[np.ndarray, tuple]:
    """Repeat border pixels where the screenshot cuts the board off."""
    left, top, right, bottom = overhang(box, image.shape[1], image.shape[0])
    if any((left, top, right, bottom)):
        image = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_REPLICATE
        )
    x, y, w, h = box
    return image, (x + left, y + top, w, h)


def board_labels(placement: str, orientation: str) -> list[str]:
    """Class names in visual row-major order."""
    board = chess.Board(None)
    board.set_board_fen(placement)
    flip = 56 if orientation == "white" else 7
    pieces = (board.piece_at(i ^ flip) for i in range(64))
    return [category(p.symbol() if p else None).name for p in pieces]


def propose(root: Path) -> list[dict]:
    """Initial records. Every one stays pending until somebody accepts it."""
    rows = io.rows(root / "images.jsonl")
    images = {r["path"]: read_image(root / r["path"]) for r in rows}
    common = {}
    for kind, cells in CELLS.items():
        found = [
            v
            for r in rows
            if r["kind"] == kind
            for v in estimate_box(images[r["path"]], cells)[1]["pitch"]
        ]
        # Images of one archive share a scale. Textures disturb single fits.
        common[kind] = float(np.median(found)) if found else None
    records = []
    counters: dict[str, int] = {}
    for row in rows:
        kind = row["kind"]
        counters[kind] = counters.get(kind, 0) + 1
        box, fit = estimate_box(images[row["path"]], CELLS[kind], common[kind])
        records.append(
            dict(
                id=f"{kind}_{counters[kind]:02d}",
                **row,
                cells=CELLS[kind],
                box=box,
                fit=fit,
                orientation="white",
                labels=["empty"] * CELLS[kind] ** 2,
                group="",
                style_id="",
                theme_id="",
                category="",
                status="pending",
                note="",
                reviewer="",
            )
        )
    save(root, records)
    return records


def path_of(root: Path) -> Path:
    return root / "annotations.json"


def load(root: Path) -> list[dict]:
    if not path_of(root).is_file():
        raise ValueError("No annotations. Use --annotate first")
    return io.read(path_of(root))


def save(root: Path, records: list[dict]) -> None:
    if (root / "frozen.json").is_file():
        raise ValueError("Annotations are frozen and cannot be changed")
    io.write(path_of(root), records)


def review(records: list[dict], identifier: str, reviewer: str, **changes) -> dict:
    """Apply one human decision."""
    row = next((r for r in records if r["id"] == identifier), None)
    if row is None or set(changes) - set(FIELDS):
        raise ValueError(f"Unknown annotation or field: {identifier}")
    row.update(changes, reviewer=reviewer)
    return row


def check(row: dict) -> None:
    """Raise when a reviewed record is incomplete or impossible."""
    name = row["id"]
    x, y, w, h = row["box"]
    n = row["cells"]
    names = {c.name for c in CLASSES} | {AMBIGUOUS}
    if any(type(v) is not int for v in row["box"]) or (
        max(overhang(row["box"], row["width"], row["height"])) > 0.06 * max(w, h)
    ):
        raise ValueError(f"{name}: board box outside the image")
    if min(w, h) < 16 * n or abs(w - h) > 0.06 * max(w, h):
        raise ValueError(f"{name}: board box is not nearly square")
    if row["cells"] != CELLS[row["kind"]] or len(row["labels"]) != n * n:
        raise ValueError(f"{name}: wrong number of labels")
    if set(row["labels"]) - names:
        raise ValueError(f"{name}: unknown label")
    if row["orientation"] not in ("white", "black"):
        raise ValueError(f"{name}: orientation missing")
    if row["category"] not in CATEGORIES[row["kind"]]:
        raise ValueError(f"{name}: unknown category")
    if row["status"] not in STATUSES or not row["reviewer"]:
        raise ValueError(f"{name}: not reviewed")
    if row["status"] == "excluded" and not row["note"]:
        raise ValueError(f"{name}: an exclusion needs a reason")
    if row["kind"] == "boards" and row["status"] == "accepted":
        if AMBIGUOUS in row["labels"]:
            raise ValueError(f"{name}: a full board needs 64 certain labels")
        if [row["labels"].count(k) for k in ("white_king", "black_king")] != [1, 1]:
            raise ValueError(f"{name}: expected one king per side")
        if not row["group"] or not row["style_id"] or not row["theme_id"]:
            raise ValueError(f"{name}: group, style or theme missing")
    if row["kind"] == "backgrounds" and set(row["labels"]) != {"empty"}:
        raise ValueError(f"{name}: a background must be empty")


def digest(root: Path) -> str:
    total = sha256(path_of(root).read_bytes())
    for row in load(root):
        total.update((root / row["path"]).read_bytes())
    return total.hexdigest()


def reference_squares(root: Path, row: dict) -> np.ndarray:
    """RGB squares (n, 64, 64, 3) in visual order from the reference box."""
    image, box = complete(read_image(root / row["path"]), row["box"])
    if row["cells"] == 8:
        return board_squares(image, box, row["orientation"])
    return preview_squares(image, box, row["cells"])


def board_squares(image: np.ndarray, box, orientation: str) -> np.ndarray:
    """The unchanged Phase 3 extractor and its 64x64 conversion."""
    grid = GridExtractor(GridConfig(orientation=orientation)).extract(image, tuple(box))
    validate_grid(grid)
    return batch(grid, mode="rgb")


def preview_squares(image: np.ndarray, box, cells: int) -> np.ndarray:
    """Small previews use the same edges rule and the same square conversion."""
    x, y, w, h = box
    xs = [x + round(i * w / cells) for i in range(cells + 1)]
    ys = [y + round(i * h / cells) for i in range(cells + 1)]
    return np.stack(
        [
            process(image[ys[r] : ys[r + 1], xs[c] : xs[c + 1]], mode="rgb")
            for r in range(cells)
            for c in range(cells)
        ]
    )


def validate(root: Path) -> dict:
    """Check every record and image, then freeze the reference once."""
    records = load(root)
    images = io.rows(root / "images.jsonl")
    if [r["path"] for r in records] != [i["path"] for i in images]:
        raise ValueError("Annotations do not cover the imported images")
    pending = [r["id"] for r in records if r["status"] == "pending"]
    if pending:
        raise ValueError(f"Pending annotations: {', '.join(pending)}")
    for row in records:
        check(row)
        data = (root / row["path"]).read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"{row['id']}: image differs from the import")
    path = root / "frozen.json"
    value = digest(root)
    if path.is_file():
        if io.read(path)["signature"] != value:
            raise ValueError("Reference changed after it was frozen")
        return io.read(path)
    info = dict(
        version=root.name,
        frozen_at=datetime.now().isoformat(timespec="seconds"),
        signature=value,
        accepted=sum(r["status"] == "accepted" for r in records),
        excluded=[r["id"] for r in records if r["status"] == "excluded"],
        ambiguous_squares=sum(
            r["labels"].count(AMBIGUOUS) for r in records if r["status"] == "accepted"
        ),
        chessvision=__version__,
    )
    io.write(path, info)
    return info


def open_reference(root: Path) -> tuple[dict, list[dict]]:
    if not (root / "frozen.json").is_file():
        raise ValueError("Freeze the annotations with --validate first")
    return validate(root), load(root)


def overlay(image: np.ndarray, box, cells: int, color=(40, 40, 255)) -> np.ndarray:
    """Copy with the reference grid. The source image is never changed."""
    out = image.copy()
    x, y, w, h = box
    height, width = out.shape[:2]
    for i in range(cells + 1):
        a = min(max(x + round(i * w / cells), 0), width - 1)
        b = min(max(y + round(i * h / cells), 0), height - 1)
        cv2.line(out, (a, max(y, 0)), (a, min(y + h, height) - 1), color, 1)
        cv2.line(out, (max(x, 0), b), (min(x + w, width) - 1, b), color, 1)
    return out


def contact_sheet(root: Path, kind: str, size=380, columns=5) -> Path:
    """All overlays of one archive for manual verification."""
    tiles = []
    for row in (r for r in load(root) if r["kind"] == kind):
        image = overlay(read_image(root / row["path"]), row["box"], row["cells"])
        scale = size / max(image.shape[:2])
        shown = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        tile = np.full((size + 26, size + 6, 3), 255, np.uint8)
        tile[24 : 24 + shown.shape[0], : shown.shape[1]] = shown[:size, :size]
        text = f"{row['id']} {row['status']} {row['box']}"
        label(tile, text, 4, 16, 0.42, (20, 20, 20))
        tiles.append(tile)
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % columns)
    sheet = np.vstack(
        [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    )
    path = root / f"contact_{kind}.png"
    io.save_image(path, sheet)
    return path
