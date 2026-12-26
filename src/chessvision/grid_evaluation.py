"""Independent grid experiments. Only synthetic scenes are used."""

import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__
from .detection.board_detector import BoardDetector
from .detection.models import DetectionConfig
from .detection.synthetic import Scene, random_scene, render_scene
from .grid import GridConfig, GridExtractor
from .grid.grid_extractor import compute_geometry, geometry
from .grid.grid_validator import reconstruct
from .grid.models import Box, Geometry
from .grid.square_processor import batch


def timing(values: list[float]) -> dict:
    return dict(mean_ms=float(np.mean(values)), p95_ms=float(np.percentile(values, 95)))


def benchmark_grid(config: GridConfig, repeats: int = 30) -> dict:
    """Time uncached geometry, warmed extraction, and fresh normalized batches."""
    rng = np.random.default_rng(31003)
    extractor = GridExtractor(config)
    dimensions = [
        (100, 100),
        (497, 497),
        (641, 641),
        (800, 800),
        (803, 803),
        (803, 797),
    ]
    timings = {"geometry": [], "extraction": [], "preprocessing": []}
    by_size = {}
    for w, h in dimensions:
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        box = (0, 0, w, h)
        batch(extractor.extract(frame, box))
        current = {stage: [] for stage in timings}
        for _ in range(repeats):
            start = perf_counter()
            compute_geometry(box)
            middle = perf_counter()
            grid = extractor.extract(frame, box)
            extracted = perf_counter()
            batch(grid)
            done = perf_counter()
            current["geometry"].append(1000 * (middle - start))
            current["extraction"].append(1000 * (extracted - middle))
            current["preprocessing"].append(1000 * (done - extracted))
        for key, values in current.items():
            timings[key].extend(values)
        by_size[f"{w}x{h}"] = {k: timing(v) for k, v in current.items()}
    return dict(
        version=__version__,
        runs=repeats * len(dimensions),
        size=config.size,
        inner_margin=config.inner_margin,
        by_size=by_size,
        **{key: timing(values) for key, values in timings.items()},
    )


def reference(scene: Scene) -> np.ndarray:
    """Ground truth from the generator's native raster before resampling.

    Fractional scaled transition edges avoid pretending a blended edge has an
    exact integer location. Edges remain in the original input frame.
    """
    native = np.rint(np.linspace(0, scene.size, 9))
    offsets = native * (round(scene.size * scene.scale) / scene.size)
    return np.array(scene.position)[:, None] + offsets


def alignment(g: Geometry, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 64 continuous-rectangle IoUs and 18 absolute axis errors."""
    edges = np.array((g.xs, g.ys)) + np.array(g.box[:2])[:, None]
    overlap = np.maximum(
        0,
        np.minimum(edges[:, 1:], truth[:, 1:])
        - np.maximum(edges[:, :-1], truth[:, :-1]),
    )
    intersection = np.outer(overlap[1], overlap[0])
    widths, heights = np.diff(edges)
    tw, th = np.diff(truth)
    union = np.outer(heights, widths) + np.outer(th, tw) - intersection
    return (intersection / union).ravel(), np.abs(edges - truth).ravel()


def distribution(scores: np.ndarray, errors: np.ndarray) -> dict:
    return dict(
        squares=int(scores.size),
        mean_iou=float(scores.mean()),
        min_iou=float(scores.min()),
        percent_ge_095=float((scores >= 0.95).mean() * 100),
        mean_boundary_px=float(errors.mean()),
        max_boundary_px=float(errors.max()),
    )


def sensitivity() -> list[dict]:
    """Translate boxes without changing their dimensions on padded canvases."""
    results = []
    for side in (100, 497, 641, 800, 803):
        scene = Scene(size=side, position=(10, 10), canvas=(side + 20, side + 20))
        truth = reference(scene)
        for delta in (0, 1, 2, 3, 5):
            for dy in [0, delta] if delta else [0]:
                box: Box = (10 + delta, 10 + dy, side, side)
                results.append(
                    dict(
                        side=side,
                        dx=delta,
                        dy=dy,
                        **distribution(*alignment(geometry(box), truth)),
                    )
                )
    return results


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_grid(
    root: Path, config: GridConfig, detection: DetectionConfig, count: int = 300
) -> dict:
    """Evaluate localization separately from exact crop reconstruction."""
    detector = BoardDetector(detection)
    extractor = GridExtractor(config)
    rows = []
    scores = []
    errors = []
    latencies = []
    processing = []
    different = 0
    for index in range(count):
        scene = random_scene(index, "grid", True)
        frame = render_scene(scene)
        result = detector.detect(frame)
        row = dict(
            seed=scene.seed,
            truth=scene.box,
            prediction=result.bounding_box,
            reason=result.rejection_reason,
        )
        if result.bounding_box:
            grid = extractor.extract(
                frame,
                result.bounding_box,
                frame_id=str(scene.seed),
                confidence=result.confidence_score,
            )
            latencies.append(grid.extraction_ms)
            start = perf_counter()
            batch(grid)
            processing.append(1000 * (perf_counter() - start))
            x, y, w, h = grid.geometry.box
            mismatches = int(
                np.any(reconstruct(grid) != frame[y : y + h, x : x + w], axis=2).sum()
            )
            different += mismatches
            ious, offsets = alignment(grid.geometry, reference(scene))
            scores.append(ious)
            errors.append(offsets)
            row.update(
                **distribution(ious, offsets),
                reconstruction_pixels=mismatches,
                extraction_ms=latencies[-1],
                preprocessing_ms=processing[-1],
            )
        rows.append(row)
    if not scores:
        raise ValueError("No grid detected on synthetic scenes")
    output = root / "artifacts" / "grid" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    all_scores = np.concatenate(scores)
    summary = dict(
        version=__version__,
        boards=count,
        detected=len(scores),
        missed=count - len(scores),
        reconstruction_error_pixels=different,
        **distribution(all_scores, np.concatenate(errors)),
        end_to_end_percent_ge_095=float(
            (all_scores >= 0.95).sum() * 100 / (count * 64)
        ),
        extraction=timing(latencies),
        preprocessing=timing(processing),
        standardized_size=config.size,
        margin=config.inner_margin,
    )
    fields = dict.fromkeys(k for row in rows for k in row)
    _csv(output / "boards.csv", [fields | row for row in rows])
    _csv(output / "offsets.csv", sensitivity())
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return dict(summary, folder=str(output))
