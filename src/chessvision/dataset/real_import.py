"""Opt-in human review of exactly one user-specified Phase 3 export."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import chess
import cv2
import numpy as np

from chessvision.grid import Grid, GridConfig, GridExtractor
from chessvision.grid.square_processor import process
from chessvision.visualization.render import MINT, WHITE, label

from . import manifest as io
from .labeler import label as position_label
from .position_generator import checked
from .statistics import panel


def _load(path: Path):
    data = cv2.imdecode(
        np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED
    )
    if data is None:
        raise ValueError("Unreadable export")
    return data


def prepare(folder: Path, fen: str, orientation: str) -> tuple[Grid, chess.Board]:
    """Validate original PNGs, metadata and explicit orientation before review."""
    board = checked(fen)
    meta = io.read(folder / "metadata.json")
    cfg = GridConfig(orientation=orientation)
    if meta["orientation"] != cfg.orientation.name:
        raise ValueError("Orientation differs from the supplied export")
    grid = GridExtractor(cfg).extract(
        _load(folder / "board.png"), frame_id=meta["frame_id"]
    )
    if (
        list(grid.geometry.xs) != meta["x_edges"]
        or list(grid.geometry.ys) != meta["y_edges"]
        or len(meta["squares"]) != 64
        or meta["width"] != grid.board.shape[1]
        or meta["height"] != grid.board.shape[0]
    ):
        raise ValueError("Export grid mismatch")
    for cell, record in zip(grid.squares, meta["squares"], strict=True):
        path = folder / "squares" / f"{cell.algebraic}.png"
        if (
            record["algebraic"] != cell.algebraic
            or record["frame_id"] != grid.frame_id
            or list(cell.board_box) != record["board_box"]
            or not np.array_equal(cell.image, _load(path))
        ):
            raise ValueError(f"Export mismatch: {cell.algebraic}")
    return grid, board


def review(grid: Grid, board: chess.Board) -> bool:
    """Require a human to compare images and supplied FEN before accepting."""
    card = panel(850, 1040)
    label(card, "Check all 64 squares against the supplied FEN", 20, 36, 0.75, MINT, 2)
    for s in grid.squares:
        x, y = 18 + s.column * 127, 56 + s.row * 93
        card[y : y + 64, x + 24 : x + 88] = cv2.resize(s.image, (64, 64))
        name = (
            position_label(board, s.algebraic)
            .name.replace("white_", "W ")
            .replace("black_", "B ")
        )
        label(card, s.algebraic + " " + name, x, y + 81, 0.42, WHITE)
    label(
        card,
        "Y  Confirm every label     /     Any other key cancels",
        22,
        830,
        0.68,
        MINT,
    )
    try:
        cv2.imshow("ChessVision | Manual review", card)
        return cv2.waitKey(0) in (ord("y"), ord("Y"))
    finally:
        cv2.destroyAllWindows()


def import_export(
    folder: Path, fen: str, orientation: str, output: Path
) -> Path | None:
    grid, board = prepare(folder, fen, orientation)
    if not review(grid, board):
        return None
    parent = output / "real_reviewed"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / uuid4().hex
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "reviewed"
        rows = []
        for s in grid.squares:
            item = position_label(board, s.algebraic)
            name = f"{s.algebraic}.png"
            io.save_image(stage / name, process(s.image, mode="bgr"))
            rows.append(
                dict(
                    coordinate=s.algebraic,
                    class_id=item.id,
                    class_name=item.name,
                    path=name,
                )
            )
        io.write(
            stage / "review.json",
            dict(
                fen=board.fen(),
                orientation=orientation,
                frame_id=grid.frame_id,
                confirmation="manual",
                samples=rows,
            ),
        )
        stage.rename(dest)
    return dest
