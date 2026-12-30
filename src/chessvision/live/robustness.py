"""Diagnostic pictures with one controlled change at a time (Phase 8.5).

The pictures are drawn from reviewed training boards. They show how the frozen
recognizer reacts and are not an independent validation.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import Box, DetectionConfig, iou
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.square_processor import batch

from .confidence import uncertain
from .models import LiveSettings
from .scenes import Painter, Scene

SIZES = (400, 480, 520, 600, 640, 720, 744, 800, 900)
FENS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1",
    "2kr3r/pp1q1ppp/2n1bn2/3p4/3P4/2NBBN2/PPQ2PPP/R4RK1",
    "8/5pk1/6p1/1R5p/3b3P/6P1/r4P2/4N1K1",
    "8/2P5/1k6/8/3q4/8/5K2/1B4r1",
)
HELD = ((0.05, 0.05), (0.1, 0), (0.15, 0.05), (0.25, 0.1), (0.5, 0), (0.5, 0.5))
COUNTS = ("pictures", "squares", "wrong", "exact", "flagged")
OFFSETS = (0, 1, 2, 3, 4, 6, 8, 10)


def cases() -> list[tuple[str, str, Scene]]:
    """(group, condition, scene) without the direct box offsets."""
    out = []
    for fen in FENS:
        base = Scene(fen=fen)
        for size in SIZES:
            out.append(("size", str(size), replace(base, size=size)))
            for zoom in ("linear", "area", "cubic"):
                scaled = replace(base, size=size, zoom=zoom)
                out.append(("interpolation", f"{zoom} {size}", scaled))
        for canvas in ((800, 720), (1280, 1000), (1920, 1080), (2560, 1440)):
            where = replace(base, canvas=canvas, at=(37, 41))
            out.append(("window", f"{canvas[0]}x{canvas[1]}", where))
        for orientation in ("white", "black"):
            out.append(
                ("orientation", orientation, replace(base, orientation=orientation))
            )
        occupied = [(i, c) for i, c in enumerate(base.labels) if c != "empty"]
        for n, (i, _) in enumerate(occupied[:: max(1, len(occupied) // 6)]):
            row, col = divmod(i, 8)
            name = "abcdefgh"[col] + str(8 - row)
            out += [
                ("selected square", "yellow", replace(base, marked=(name,))),
                ("check warning", "red", replace(base, check=name)),
                ("missing piece", "one hidden", replace(base, hidden=(name,))),
                (
                    "cursor",
                    ("centre", "edge")[n % 2],
                    replace(base, cursor=(col + (0.5, 0.92)[n % 2], row + 0.4)),
                ),
            ]
        empty = [i for i, c in enumerate(base.labels) if c == "empty"]
        for k in range(0, len(empty) - 5, max(1, len(empty) // 4)):
            names = ["abcdefgh"[i % 8] + str(8 - i // 8) for i in empty[k : k + 5]]
            out.append(("last move", "two yellow", replace(base, marked=(*names[:2],))))
            out.append(("legal move dots", "five dots", replace(base, dots=(*names,))))
        for i, piece in occupied[:: max(1, len(occupied) // 6)]:
            row, col = divmod(i, 8)
            name = "abcdefgh"[col] + str(8 - row)
            for dx, dy in HELD:
                sign = 1 if row < 4 else -1
                held = replace(
                    base,
                    hidden=(name,),
                    floating=(
                        (piece, col + (dx if col < 7 else -dx), row + sign * dy),
                    ),
                    marked=(name,),
                )
                out.append(("moving piece", f"{dx:.2f}, {dy:.2f} squares", held))
    return out


def touched(scene: Scene) -> np.ndarray:
    """Squares that a floating piece or a cursor may cover."""
    out = np.zeros(64, bool)
    for _, col, row in scene.floating:
        for r in range(8):
            for c in range(8):
                out[8 * r + c] |= abs(c - col) < 0.99 and abs(r - row) < 0.99
    if scene.cursor:
        c, r = scene.cursor
        for dc, dr in ((0, 0), (0.25, 0), (0, 0.35), (0.25, 0.35)):
            if r + dr < 8 and c + dc < 8:
                out[8 * int(r + dr) + int(c + dc)] = True
    return out


def read(engine, frame, box: Box, settings: LiveSettings):
    grid = GridExtractor(GridConfig()).extract(frame, box)
    squares = batch(grid, mode="rgb")
    result = engine.classify(squares)
    return result, uncertain(result, squares, settings, engine.placement)


def _add(table: dict, key: str, **values) -> None:
    row = table.setdefault(key, {})
    for name, value in values.items():
        row.setdefault(name, []).append(value)


def _summary(rows: dict) -> dict:
    out = {}
    for key, row in rows.items():
        n = len(row["found"])
        out[key] = dict(
            pictures=n,
            boards_found=int(sum(row["found"])),
            max_box_error_px=max(row["error"], default=None),
        )
        for engine in {k.split(":")[0] for k in row if ":" in k}:
            part = {k.split(":")[1]: v for k, v in row.items() if k.startswith(engine)}
            out[key][engine] = dict(
                squares=int(sum(part["squares"])),
                wrong=int(sum(part["wrong"])),
                exact_boards=int(sum(part["exact"])),
                covered_squares=int(sum(part["covered"])),
                covered_misread=int(sum(part["misread"])),
                covered_read_as_held_piece=int(sum(part["phantom"])),
                pictures_misread=int(sum(m > 0 for m in part["all_wrong"])),
                unsettled_without_any_flag=int(sum(part["silent"])),
                clean_pictures_flagged=int(sum(part["false_flag"])),
                lowest_score=round(min(part["lowest"]), 4),
            )
    return out


def measure(
    painter: Painter,
    engines: dict,
    settings: LiveSettings | None = None,
    detection: DetectionConfig | None = None,
    progress: Callable[[str], None] | None = None,
    limit: int | None = None,
) -> dict:
    """Detector and every engine on the same pictures. Weights never change."""
    settings, detector = settings or LiveSettings(), BoardDetector(detection)
    groups, details, offsets = {}, {}, {}
    work = cases()[:limit]
    names = [c.name for c in CLASSES]
    for n, (group, condition, scene) in enumerate(work):
        frame = painter.draw(scene)
        found = detector.detect(frame)
        box = found.bounding_box
        good = box is not None and iou(box, scene.box) > 0.9
        values = dict(found=good, error=None)
        if good:
            values["error"] = max(
                abs(a - b) for a, b in zip(box, scene.box, strict=True)
            )
            truth = np.array([names.index(c) for c in scene.visible])
            covered = touched(scene)
            held = [names.index(piece) for piece, _, _ in scene.floating]
            # Closer than this the piece rests on its square for any observer.
            away = any(
                max(abs(c - round(c)), abs(r - round(r))) >= 0.1
                for _, c, r in scene.floating
            )
            for key, engine in engines.items():
                result, reasons = read(engine, frame, box, settings)
                wrong = result.ids != truth
                phantom = wrong & covered & np.isin(result.ids, held)
                wrong &= ~phantom
                flagged = any(reasons)
                values |= {
                    f"{key}:squares": (~covered).sum(),
                    f"{key}:wrong": (wrong & ~covered).sum(),
                    f"{key}:exact": not (wrong & ~covered).any(),
                    f"{key}:covered": covered.sum(),
                    f"{key}:misread": (wrong & covered).sum(),
                    f"{key}:all_wrong": wrong.sum(),
                    f"{key}:phantom": phantom.sum(),
                    f"{key}:silent": (wrong.any() or away) and not flagged,
                    f"{key}:false_flag": not wrong.any()
                    and flagged
                    and not scene.floating,
                    f"{key}:lowest": float(result.score.min()),
                }
        else:
            values.pop("error")
        for table, key in ((groups, group), (details, f"{group} / {condition}")):
            _add(table, key, **values)
            table[key].setdefault("error", [])
        if progress and n % 100 == 0:
            progress(f"{n} / {len(work)}")
    for size in (400, 640, 900):
        for fen in FENS:
            scene = Scene(fen=fen, size=size)
            frame = painter.draw(scene)
            truth = np.array([names.index(c) for c in scene.labels])
            for px in OFFSETS:
                for dx, dy in ((px, 0), (0, px), (-px, -px)):
                    x, y, w, h = scene.box
                    box = x + dx, y + dy, w, h
                    for key, engine in engines.items():
                        result, reasons = read(engine, frame, box, settings)
                        row = offsets.setdefault(f"{size}", {}).setdefault(f"{px}", {})
                        one = row.setdefault(
                            key,
                            dict(pictures=0, squares=0, wrong=0, exact=0, flagged=0),
                        )
                        wrong = int((result.ids != truth).sum())
                        one["pictures"] += 1
                        one["squares"] += 64
                        one["wrong"] += wrong
                        one["exact"] += wrong == 0
                        one["flagged"] += any(reasons)
    return dict(
        kind="diagnostic, drawn from training boards, not independent validation",
        settings={
            k: getattr(settings, k)
            for k in ("min_confidence", "min_separation", "edge_share", "min_overlap")
        },
        pictures=len(work),
        groups=_summary(groups),
        details=_summary(details),
        box_offset=offsets,
    )
