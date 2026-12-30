"""Analysis and local 13-class gallery of one verified reference screenshot."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import DetectionConfig, iou
from chessvision.evaluation.real.annotation import START, estimate_box, overhang
from chessvision.evaluation.real.importer import default_external, read_image
from chessvision.visualization.render import MINT, MUTED, label

from . import squares as px

NAME = "reference.png"


def default_reference() -> Path:
    return default_external() / "specialist"


def find(path: Path | None = None) -> Path:
    """The named file, or the only PNG in the reference folder."""
    path = path or default_reference() / NAME
    if path.is_file():
        return path
    others = sorted(path.parent.glob("*.png")) if path.parent.is_dir() else []
    if path.name == NAME and len(others) == 1:
        return others[0]
    raise ValueError(f"Reference image missing: {path}")


def boundary(image: np.ndarray) -> tuple[list[int], dict]:
    """Grid fit first, checked by the independent board detector."""
    box, fit = estimate_box(image, 8)
    height, width = image.shape[:2]
    found = BoardDetector(DetectionConfig()).detect(image)
    auto = [int(v) for v in found.bounding_box] if found.bounding_box else None
    x, y, w, h = box
    return box, dict(
        **fit,
        margins=dict(left=x, top=y, right=width - x - w, bottom=height - y - h),
        overhang=overhang(box, width, height),
        detector_box=auto,
        detector_score=round(float(found.confidence_score), 4),
        detector_iou=round(iou(tuple(auto), tuple(box)), 4) if auto else None,
    )


def _spread(values) -> dict:
    values = np.asarray(values, np.float64)
    return dict(
        mean=values.mean(0).round(2).tolist(),
        std=values.std(0).round(3).tolist(),
        minimum=values.min(0).round(2).tolist(),
        maximum=values.max(0).round(2).tolist(),
    )


def analyze(image: np.ndarray, placement=START, orientation="white") -> dict:
    """Every number comes from the unscaled pixels of this one image."""
    box, geometry = boundary(image)
    if any(geometry["overhang"]):
        raise ValueError("The board is cut off at the image border")
    cells = px.cut(image, box, orientation)
    labels = px.board_labels(placement, orientation)
    rows = [
        dict(square=s.algebraic, label=name, tone=px.tone(s.algebraic))
        | px.measure(s.image)
        for s, name in zip(cells, labels, strict=True)
    ]
    warnings = px.suspicious(cells, labels)
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["label"]].append(r)
    classes = {}
    for item in CLASSES:
        found = by_class[item.name]
        entry = dict(samples=len(found), tones=sorted({r["tone"] for r in found}))
        if item.id and found:
            entry.update(
                foreground_rgb=_spread([r["foreground_rgb"] or [0] * 3 for r in found])[
                    "mean"
                ],
                coverage=round(float(np.mean([r["coverage"] for r in found])), 4),
                box_size=np.mean([(r["box"] or [0] * 4)[2:] for r in found], 0)
                .round(2)
                .tolist(),
                center_offset=np.mean([r["center_offset"] or [0, 0] for r in found], 0)
                .round(2)
                .tolist(),
                contrast={
                    t: round(
                        float(
                            np.mean(
                                [r["contrast"] or 0 for r in found if r["tone"] == t]
                            )
                        ),
                        2,
                    )
                    for t in entry["tones"]
                },
            )
        classes[item.name] = entry
    empties = {
        t: [r for r in by_class["empty"] if r["tone"] == t] for t in ("light", "dark")
    }
    pictures = [
        (name, px.tone(s.algebraic), s.image)
        for s, name in zip(cells, labels, strict=True)
    ]
    height, width = image.shape[:2]
    return dict(
        image=dict(width=width, height=height),
        box=box,
        geometry=geometry,
        square_sizes=sorted({(s.width, s.height) for s in cells}),
        placement=placement,
        orientation=orientation,
        square_colors_rgb={
            t: _spread([r["background_rgb"] for r in rows if r["tone"] == t])
            for t in ("light", "dark")
        },
        empty_pixel_std={
            t: np.mean([r["background_std"] for r in v], 0).round(3).tolist()
            for t, v in empties.items()
            if v
        },
        highlighted=px.highlighted(cells),
        classes=classes,
        missing_classes=[c.name for c in CLASSES if not by_class[c.name]],
        single_tone=[
            k for k, v in classes.items() if v["samples"] and len(v["tones"]) == 1
        ],
        exact_mattes=sorted(px.mattes(pictures)),
        label_warnings=warnings,
        squares=rows,
        scope=(
            "One screenshot of one position. It describes the theme. "
            "It says nothing about other positions, sizes or sessions."
        ),
    )


def gallery(image: np.ndarray, result: dict, size=132) -> np.ndarray:
    """One row per class: light square, dark square, silhouette, matte."""
    cells = px.cut(image, result["box"], result["orientation"])
    rows = list(zip(cells, result["squares"], strict=True))
    alphas = px.mattes([(r["label"], r["tone"], s.image) for s, r in rows])
    step, side = size + 14, 190
    out = panel(60 + step * len(CLASSES), side + 4 * step + 10)
    for i, title in enumerate(("light", "dark", "silhouette", "matte")):
        label(out, title, side + i * step, 40, 0.5, MUTED)
    for n, item in enumerate(CLASSES):
        y = 56 + n * step
        label(out, item.name, 14, y + size // 2, 0.5, MINT)
        found = [(s, r) for s, r in rows if r["label"] == item.name]
        tiles = [
            next((s.image for s, r in found if r["tone"] == t), None)
            for t in ("light", "dark")
        ]
        first = next((t for t in tiles if t is not None), None)
        shape = None if first is None or not item.id else px.silhouette(first) * 255
        tiles.append(None if shape is None else cv2.cvtColor(shape, cv2.COLOR_GRAY2BGR))
        cut = alphas.get(item.name)
        tiles.append(None if cut is None else px.place(cut, (190, 120, 200)))
        for i, tile in enumerate(tiles):
            x = side + i * step
            if tile is None:
                label(out, "none", x + 40, y + size // 2, 0.45, MUTED)
            else:
                out[y : y + size, x : x + size] = cv2.resize(tile, (size, size))
    return out


def run(root: Path, path: Path | None = None) -> dict:
    """Copy the original bytes once and write analysis and gallery locally."""
    source = find(path)
    data = source.read_bytes()
    image = read_image(source)
    result = dict(source=source.name, sha256=sha256(data).hexdigest()) | analyze(image)
    folder = root / "reference"
    copy = folder / f"{result['sha256'][:16]}{source.suffix.lower()}"
    if not copy.is_file():
        io.atomic(copy, data)
    result["copy"] = copy.name
    io.write(folder / "analysis.json", result)
    io.save_image(folder / "gallery.png", gallery(image, result))
    cells = px.cut(image, result["box"], result["orientation"])
    for s, row in zip(cells, result["squares"], strict=True):
        target = folder / "squares" / row["label"] / f"{s.algebraic}.png"
        io.save_image(target, s.image)
    return result
