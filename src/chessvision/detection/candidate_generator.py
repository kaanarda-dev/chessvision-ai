"""Locate seven regularly spaced color transitions, or closed square outlines."""

import cv2
import numpy as np

from chessvision.processing.image_converter import Image

from .models import Box, DetectionConfig, iou, scale_box


def difference(a: Image, b: Image) -> Image:
    """Max-channel contrast preserves transitions of equal luminance."""
    blue, green, red = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(blue, green), red)


def edge_map(frame: Image) -> Image:
    edges = np.zeros(frame.shape[:2], np.uint8)
    if min(edges.shape) < 2:
        return edges
    edges[:, 1:] = difference(frame[:, 1:], frame[:, :-1])
    edges[1:] = cv2.max(edges[1:], difference(frame[1:], frame[:-1]))
    return edges


def _runs(profile: np.ndarray, minimum: int, maximum: int) -> list[tuple]:
    """Vote for a spacing from pairs of peaks, then fit all seven grid lines."""
    n = len(profile)
    strength = np.maximum(0, profile - np.median(profile))
    peaks = (
        np.flatnonzero(
            (strength[1:-1] > strength[:-2])
            & (strength[1:-1] >= strength[2:])
            & (strength[1:-1] > 0.25)
        )
        + 1
    )
    if len(peaks) < 5:
        return []
    peaks = peaks[np.argsort(-strength[peaks])[:100]]
    a, b = np.where(
        (peaks[None, :] - peaks[:, None] >= minimum * 0.75 - 1)
        & (peaks[None, :] - peaks[:, None] <= maximum * 0.75 + 1)
    )
    step = (peaks[b] - peaks[a]) / 6
    left = peaks[a] - step
    ok = (left >= -2) & (left + 8 * step <= n + 2)
    if not ok.any():
        return []
    points = np.rint(left[ok, None] + step[ok, None] * np.arange(1, 8)).astype(int)
    around = points[:, :, None] + np.arange(-1, 2)
    hits = strength[around]
    lines = points + hits.argmax(axis=2) - 1
    values = hits.max(axis=2)
    support = np.minimum(values, np.median(values, axis=1)[:, None] * 1.5)
    rank = support.mean(axis=1)
    runs = []
    for i in np.argsort(-rank)[:60]:
        if rank[i] < 0.30 or np.count_nonzero(values[i] > rank[i] * 0.30) < 6:
            continue
        spacing = lines[i] @ np.arange(-3, 4) / 28
        center = lines[i].mean()
        first, last = (
            max(0, round(float(center - 4 * spacing))),
            min(n, round(float(center + 4 * spacing))),
        )
        size = last - first
        if minimum <= size <= maximum and all(
            abs(first - x) + abs(size - w) > 3 for x, w, _ in runs
        ):
            runs.append((first, size, float(rank[i])))
        if len(runs) >= 32:
            break
    return runs


def _project(frame: Image, minimum: int, maximum: int) -> list[tuple[float, Box]]:
    h, w = frame.shape[:2]
    rows = frame[:: max(1, h // 240)]
    cols = np.ascontiguousarray(frame[:, :: max(1, w // 240)])
    dx = difference(rows[:, 1:], rows[:, :-1])
    dy = difference(cols[1:], cols[:-1])
    xs = _runs(np.r_[0, np.minimum(dx, 18).mean(axis=0)], minimum, maximum)
    ys = _runs(np.r_[0, np.minimum(dy, 18).mean(axis=1)], minimum, maximum)
    return sorted(
        (
            (sx * sy, (x, y, bw, bh))
            for x, bw, sx in xs
            for y, bh, sy in ys
            if abs(bw - bh) <= 0.3 * max(bw, bh)
        ),
        reverse=True,
    )


def _prioritize(
    frame: Image, ranked: list[tuple[float, Box]], tolerance: float
) -> list[Box]:
    """Cheap phase check before spending the full verification budget."""
    boxes = [b for _, b in ranked if abs(b[2] - b[3]) <= max(b[2:]) * tolerance]
    if len(boxes) < 2:
        return boxes
    x, y, w, h = np.array(boxes).T[:, :, None]
    offsets = (np.arange(8) + 0.15) / 8
    xs = (x + w * offsets).astype(int)
    ys = (y + h * offsets).astype(int)
    samples = frame[ys[:, :, None], xs[:, None, :]].astype(np.int16)
    dx = np.max(np.abs(np.diff(samples, axis=2)), axis=3)
    dy = np.max(np.abs(np.diff(samples, axis=1)), axis=3)
    # At the correct phase, transitions occur on both axes, even at the ends.
    rank = np.minimum(dx, 15).mean(axis=(1, 2)) + np.minimum(dy, 15).mean(axis=(1, 2))
    rank *= (np.minimum(w, h) / np.maximum(w, h)).ravel() ** 5
    return [boxes[i] for i in np.argsort(-rank, kind="stable")]


def _contours(frame: Image) -> list[Box]:
    """Fallback proposals from connected borders on a capped working scale."""
    h, w = frame.shape[:2]
    scale = min(1, 720 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if min(size) < 12:
        return []
    reduced = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    edges = edge_map(reduced)
    mask = cv2.threshold(edges, 10, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if min(bw, bh) >= 12 and abs(bw - bh) < 0.15 * max(bw, bh):
            boxes.append(scale_box((x, y, bw - 1, bh - 1), size, (w, h)))
    return sorted(boxes, key=lambda b: -b[2])


def proposals(frame: Image, cfg: DetectionConfig) -> list[tuple[Box, str]]:
    h, w = frame.shape[:2]
    limit = min(h, w, cfg.max_size or max(h, w))
    if limit < cfg.min_size:
        return []
    ranked = _project(frame, cfg.min_size, limit)
    output: list[tuple[Box, str]] = []
    for method, boxes in (
        ("projection", _prioritize(frame, ranked, cfg.aspect_tolerance)),
        ("contour", _contours(frame)),
    ):
        for box in boxes:
            bw, bh = box[2:]
            if (
                min(bw, bh) < cfg.min_size
                or max(bw, bh) > limit
                or abs(bw - bh) > max(bw, bh) * cfg.aspect_tolerance
            ):
                continue
            if any(iou(box, other) > 0.97 for other, _ in output):
                continue
            output.append((box, method))
            if len(output) >= cfg.candidate_limit:
                return output
            if method == "projection" and len(output) >= max(
                1, cfg.candidate_limit * 3 // 4
            ):
                break
    return output
