"""Query the chess position independently of the renderer's visual indexing."""

from dataclasses import asdict

import chess
import numpy as np

from chessvision.grid import Grid, GridConfig, GridExtractor
from chessvision.grid.grid_validator import validate_grid
from chessvision.grid.square_processor import batch

from .board_renderer import render
from .classes import Category, category
from .models import Recipe
from .piece_assets import ASSETS


def label(board: chess.Board, coordinate: str) -> Category:
    piece = board.piece_at(chess.parse_square(coordinate))
    return category(None if piece is None else piece.symbol())


def labeled(
    board: chess.Board, source: dict, artwork=None
) -> tuple[Grid, np.ndarray, list[Category]]:
    recipe = Recipe(**source["recipe"])
    view = render(board, recipe, artwork)
    grid = GridExtractor(GridConfig(orientation=recipe.orientation)).extract(
        view.image, view.box, frame_id=source["board_id"]
    )
    validate_grid(grid)
    labels = []
    for square, symbol, area in zip(
        grid.squares, view.symbols, view.coverage, strict=True
    ):
        item = label(board, square.algebraic)
        if (
            item.symbol != symbol
            or (item.id and area < 0.035)
            or (not item.id and area)
        ):
            raise ValueError("Renderer and position disagree or piece hidden")
        labels.append(item)
    return grid, batch(grid, mode="rgb"), labels


def sample_record(
    source: dict, index: int, item: Category, version: str, fingerprint: str
) -> dict:
    config = Recipe(**source["recipe"])
    size = config.resolution // 8
    square = chess.square_name(index ^ (56 if config.orientation == "white" else 7))
    sid = f"{source['board_id']}_{square}"
    return dict(
        sample_id=sid,
        dataset_version=version,
        path=f"{source['split']}/{item.name}/{sid}.png",
        class_id=item.id,
        class_name=item.name,
        coordinate=square,
        index=index,
        board_id=source["board_id"],
        game_id=source["game_id"],
        position_id=source["position_id"],
        fen=source["fen"],
        split=source["split"],
        seed=source["seed"],
        fingerprint=fingerprint,
        source_dimensions=[size, size],
        output_dimensions=[64, 64],
        generation_method="legal-replay-procedural-v1",
        preprocessing="RGB uint8 64x64 margin=0",
        asset=ASSETS[config.style]["id"],
        **asdict(config),
    )
