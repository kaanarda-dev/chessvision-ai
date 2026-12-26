"""Explicit lossless grid export. Publish only fully written sets."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2

from chessvision import __version__
from chessvision.processing.image_converter import Image

from .grid_validator import validate_grid
from .models import Grid
from .square_processor import process


def metadata(grid: Grid) -> dict:
    """Build metadata with visual addresses only. No inferred piece classes."""
    g = grid.geometry
    return dict(
        application_version=__version__,
        frame_id=grid.frame_id,
        orientation=grid.config.orientation.name,
        detector_confidence=grid.confidence,
        width=g.box[2],
        height=g.box[3],
        board_frame_box=g.box,
        frame_screen_origin=grid.screen_origin,
        x_edges=g.xs,
        y_edges=g.ys,
        convention="xywh, half-open pixel edges, zero-based row-major",
        grid_config=asdict(grid.config),
        preprocessing=dict(
            size=grid.config.size,
            inner_margin_px=grid.config.inner_margin,
            downscale="INTER_AREA",
            upscale="INTER_LINEAR",
            png="uint8 color",
            normalized_tensor="RGB float32 HWC / 255",
        ),
        squares=[s.metadata() for s in grid.squares],
    )


def _png(path: Path, image: Image) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"PNG encoding failed: {path.name}")
    with path.open("xb") as output:
        output.write(encoded)


def export_grid(grid: Grid, directory: Path) -> Path:
    """Write to a private sibling, then atomically rename on the same volume."""
    validate_grid(grid)
    directory.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = directory / f"board_{stamp}_{uuid4().hex}"
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".grid-", dir=directory) as temporary:
        stage = Path(temporary) / "set"
        (stage / "squares").mkdir(parents=True)
        if grid.config.export_standardized:
            (stage / "normalized").mkdir()
        _png(stage / "board.png", grid.board)
        for square in grid.squares:
            filename = square.algebraic + ".png"
            _png(stage / "squares" / filename, square.image)
            if grid.config.export_standardized:
                _png(
                    stage / "normalized" / filename,
                    process(square.image, grid.config, mode="bgr"),
                )
        (stage / "metadata.json").write_text(
            json.dumps(metadata(grid), indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.rename(target)
    return target
