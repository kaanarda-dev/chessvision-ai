"""Separate board-level diagnostics. Never replace training geometry."""

from collections import Counter
from pathlib import Path

import numpy as np

from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import iou
from chessvision.grid import GridConfig, GridExtractor

from . import manifest as io
from .board_renderer import render
from .labeler import label
from .models import Recipe
from .position_generator import replay


def evaluate_boards(root: Path, limit: int | None = None) -> dict:
    """All 64 squares on held-out boards, regardless of balancing decisions."""
    sources = [
        s for s in io.rows(root / "manifests" / "sources.jsonl") if s["split"] == "test"
    ]
    detector = BoardDetector()
    distribution = Counter()
    overlaps = []
    cells = []
    sources = sources[:limit]
    for source in sources:
        board = replay(source)
        rendered = render(board, Recipe(**source["recipe"]))
        extractor = GridExtractor(
            GridConfig(orientation=source["recipe"]["orientation"])
        )
        truth = extractor.extract(rendered.image, rendered.box)
        for s in truth.squares:
            distribution[label(board, s.algebraic).name] += 1
        result = detector.detect(rendered.image)
        if result.bounding_box:
            overlaps.append(iou(rendered.box, result.bounding_box))
            predicted = extractor.extract(rendered.image, result.bounding_box)
            cells.extend(
                iou(a.frame_box, b.frame_box)
                for a, b in zip(truth.squares, predicted.squares, strict=True)
            )
    report = dict(
        boards=len(sources),
        natural_counts=dict(distribution),
        detected=len(overlaps),
        missed=len(sources) - len(overlaps),
        mean_board_iou=float(np.mean(overlaps)) if overlaps else None,
        mean_square_iou=float(np.mean(cells)) if cells else None,
        end_to_end_ge_095=sum(v >= 0.95 for v in cells) / max(1, len(sources) * 64),
    )
    io.write(root / "reports" / "natural_boards.json", report)
    return report
