"""Reproducible, single-target evaluation with independent random streams."""

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from chessvision import __version__
from chessvision.processing.image_converter import Image

from .board_tracker import BoardTracker, State
from .models import Box, DetectionConfig, DetectionResult, corners, iou
from .synthetic import random_scene, render_scene


def write_image(path: Path, image: Image) -> None:
    """Save a synthetic illustration, including under non-ASCII Windows paths."""
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode example")
    with path.open("xb") as stream:
        stream.write(buffer)


def example(image: Image, truth: Box | None, result: DetectionResult) -> Image:
    """Blue ground truth, green prediction, orange strongest rejection."""
    view = image.copy()
    for box, color, weight in [
        (truth, (255, 150, 35), 6),
        (result.bounding_box, (40, 235, 60), 2),
    ]:
        if box:
            x, y, w, h = box
            cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), color, weight)
    if not result.detected and result.candidates:
        x, y, w, h = max(result.candidates, key=lambda c: c.score).box
        cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), (20, 140, 255), 2)
    return view


def metrics(truth: Box | None, pred: Box | None) -> dict:
    """One prediction per image. Bad localization counts as both FP and FN."""
    overlap = iou(truth, pred) if truth and pred else 0.0
    match = overlap >= 0.5
    row = dict(
        tp=int(match),
        fp=int(bool(pred) and not match),
        fn=int(bool(truth) and not match),
        iou=overlap,
        corner_px=None,
        box_px=None,
    )
    if match:
        delta = np.array(corners(truth)) - np.array(corners(pred))
        row["corner_px"] = float(np.linalg.norm(delta, axis=1).mean())
        row["box_px"] = float(np.abs(np.subtract(truth, pred)).mean())
    return row


def summarize(rows: list[dict]) -> dict:
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    times = [r["ms"] for r in rows]
    matches = [r for r in rows if r["tp"]]
    tracked = [r["validation_ms"] for r in matches if r["validation_ms"] is not None]
    return dict(
        images=len(rows),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        **{
            "mean_" + key: float(np.mean([r[key] for r in matches]))
            if matches
            else None
            for key in ("iou", "corner_px", "box_px")
        },
        average_ms=float(np.mean(times)),
        p95_ms=float(np.percentile(times, 95)),
        validation_count=len(tracked),
        validation_mean_ms=float(np.mean(tracked)) if tracked else None,
        validation_p95_ms=float(np.percentile(tracked, 95)) if tracked else None,
    )


def _folder(root: Path, name: str) -> Path:
    path = root / "artifacts" / name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True, exist_ok=False)
    return path


def generate_samples(root: Path, count: int) -> Path:
    if not 1 <= count <= 10000:
        raise ValueError("Sample count must be between 1 and 10000")
    folder = _folder(root, "samples")
    labels = {}
    for i in range(count):
        positive = i % 3 != 2
        scene = random_scene(i if positive else i // 3, "development", positive)
        filename = f"sample_{i:04}.png"
        write_image(folder / filename, render_scene(scene))
        labels[filename] = scene.annotation()
    (folder / "annotations.json").write_text(
        json.dumps(labels, indent=2), encoding="utf8"
    )
    return folder


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(
    root: Path,
    config: DetectionConfig,
    *,
    development: bool = False,
    positives: int = 300,
    negatives: int = 150,
) -> dict:
    """Time detection alone and validation of repeated, unchanged positive frames."""
    split = "development" if development else "heldout"
    folder = _folder(root, split)
    rows = []
    examples = dict(tp=0, fp=0, fn=0)
    for positive, count in ((True, positives), (False, negatives)):
        for index in range(count):
            scene = random_scene(index, split, positive)
            image = render_scene(scene)
            tracker = BoardTracker(config)
            result = tracker.update(image)
            row = metrics(scene.box, result.bounding_box)
            validation = None
            if row["tp"]:
                check = tracker.update(image)
                if tracker.state == State.TRACKING:
                    validation = check.detection_time_ms
            row.update(
                seed=scene.seed,
                kind=scene.kind,
                truth=scene.box,
                prediction=result.bounding_box,
                ms=result.detection_time_ms,
                validation_ms=validation,
                confidence=result.confidence_score,
                method=result.detection_method,
                reason=result.rejection_reason,
                candidates=result.candidate_count,
                parameters=asdict(scene),
            )
            rows.append(row)
            for label in examples:
                if row[label] and examples[label] < 5:
                    write_image(
                        folder / f"{label}_{scene.seed}.png",
                        example(image, scene.box, result),
                    )
                    examples[label] += 1
    summary = dict(
        version=__version__,
        split=split,
        positives=positives,
        negatives=negatives,
        **summarize(rows),
    )
    _csv(folder / "summary.csv", [summary])
    _csv(folder / "images.csv", rows)
    (folder / "summary.json").write_text(
        json.dumps(
            dict(
                summary,
                configuration=asdict(config),
                numpy=np.__version__,
                opencv=cv2.__version__,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    return dict(summary, folder=str(folder))
