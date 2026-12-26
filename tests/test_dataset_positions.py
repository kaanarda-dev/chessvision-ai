"""Independent numeric and visual references for the fixed 13 classes."""

from dataclasses import asdict, replace

import chess
import numpy as np
import pytest

from chessvision.dataset.board_renderer import recipe_for, render
from chessvision.dataset.classes import CLASSES, category, registry
from chessvision.dataset.dataset_splitter import quotas, split_for
from chessvision.dataset.deduplication import (
    descriptor,
    fingerprint,
    leakage,
    near_pairs,
)
from chessvision.dataset.labeler import label, labeled
from chessvision.dataset.models import SPLITS, Plan, Recipe
from chessvision.dataset.piece_assets import STYLES, sprite
from chessvision.dataset.position_generator import checked, describe, generate, replay
from chessvision.dataset.themes import THEMES
from chessvision.grid.square_processor import process

SYMBOLS = [None, *"PNBRQKpnbrqk"]
REFERENCES = {
    "a1": 4,
    "b1": 2,
    "c1": 3,
    "d1": 5,
    "e1": 6,
    "e2": 1,
    "e4": 0,
    "e7": 7,
    "e8": 12,
    "d8": 11,
    "h8": 10,
}


@pytest.mark.parametrize("index", range(13))
def test_class_contract(index):
    item = category(index)
    assert item.symbol == SYMBOLS[index]
    expected = (
        "empty"
        if not index
        else ("white_" if index < 7 else "black_")
        + ["pawn", "knight", "bishop", "rook", "queen", "king"][(index - 1) % 6]
    )
    assert item.name == expected and item.turkish
    assert category(expected) == category(item.symbol) == item
    assert registry()["classes"][index]["id"] == index
    assert registry()["mapping_version"] == "1.0"


@pytest.mark.parametrize("side", ["white", "black"])
@pytest.mark.parametrize("style", STYLES)
def test_reference_board(side, style):
    board = chess.Board()
    spec = Recipe("garden", style, 512, side, border=8)
    image = render(board, spec)
    grid, rgb, items = labeled(board, dict(recipe=asdict(spec), board_id="known"))
    assert image.box == (8, 8, 512, 512)
    assert grid.board.shape == (512, 512, 3) and rgb.shape == (64, 64, 64, 3)
    # Independent FEN layout, reversed at both axes for Black.
    expected = "rnbqkbnrpppppppp" + "." * 32 + "PPPPPPPPRNBQKBNR"
    if side == "black":
        expected = expected[::-1]
    assert len(items) == 64
    for i, square in enumerate(grid.squares):
        symbol = None if expected[i] == "." else expected[i]
        assert image.symbols[i] == symbol == items[i].symbol
        assert (image.coverage[i] > 0) == bool(symbol)
        assert label(board, square.algebraic) == items[i]
        if square.algebraic in REFERENCES:
            assert items[i].id == REFERENCES[square.algebraic]
        np.testing.assert_array_equal(rgb[i], square.image[:, :, ::-1])
        np.testing.assert_allclose(process(square.image), rgb[i] / 255, atol=1e-6)
    assert sum(i.id == 0 for i in items) == 32


def test_artwork_diversity():
    for symbol in SYMBOLS[1:]:
        masks = {fingerprint(sprite(symbol, style)[:, :, 3]) for style in STYLES}
        assert len(masks) == 5
    seen = set()
    for theme in THEMES:
        spec = Recipe(theme, "spire", 512, "black", labels=True, material_seed=411)
        a = render(chess.Board(), spec)
        b = render(chess.Board(), spec)
        np.testing.assert_array_equal(a.image, b.image)
        seen.add(fingerprint(a.image))
    assert len(seen) >= 10
    with pytest.raises(ValueError):
        render(chess.Board(), replace(spec, resolution=517))
    with pytest.raises(ValueError):
        sprite("x", "spire")


@pytest.mark.parametrize("strategy", ["opening", "capture", "mixed"])
def test_positions(strategy):
    games = [generate(i, 12, strategy) for i in range(13)]
    assert games[0]["fen"] == chess.STARTING_FEN
    assert games[1]["promotion"]
    assert any(p["castling"] for p in games)
    assert any(p["piece_count"] < 32 for p in games)
    assert generate(6, 12, strategy) == games[6]
    assert generate(6, 13, strategy) != games[6]
    assert all(replay(g).is_valid() for g in games)
    if strategy == "mixed":
        assert min(g["piece_count"] for g in games) <= 8
    with pytest.raises(ValueError):
        replay(dict(games[1], fen=games[0]["fen"]))
    with pytest.raises(ValueError):
        replay(dict(games[0], moves=["a1a8"]))
    with pytest.raises(ValueError, match="Null move"):
        replay(dict(games[0], moves=["0000"]))


def test_transposition_and_visual_holdout():
    boards = []
    for seq in ("Nf3 Nf6 Nc3 Nc6", "Nc3 Nc6 Nf3 Nf6"):
        b = chess.Board()
        for m in seq.split():
            b.push_san(m)
        boards.append(describe(b, 2))
    a, b = boards
    assert a["position_id"] == b["position_id"] and a["game_id"] != b["game_id"]
    rows = [
        dict(
            src,
            split=split,
            board_id=i,
            sample_id=i,
            fingerprint="same",
            derived_from=0,
        )
        for i, (src, split) in enumerate(zip(boards, ("train", "test"), strict=True))
    ]
    report = leakage(rows)
    assert not report["isolated"] and report["exact_duplicates"] == 1
    assert report["cross_split"]["placement"] == 1
    assert report["cross_split"]["derived_from"] == 1
    plan = Plan(protocol="style")
    splits = [split_for(i, plan.seed) for i in range(20)]
    assert {s: splits.count(s) for s in SPLITS} == quotas(20)
    for i, split in enumerate(splits):
        spec = recipe_for(plan, i, split)
        assert (spec.style == "seal") == (split == "test")


def test_near_duplicates_are_only_candidates():
    a = np.full((64, 64, 3), 40, np.uint8)
    items = [
        ("empty", s, i, *descriptor(img))
        for i, (s, img) in enumerate(
            [("train", a), ("test", a + 3), ("validation", a + 80)]
        )
    ]
    assert fingerprint(a) != fingerprint(a + 3)
    report = near_pairs(items)
    assert report["near_candidates"] == report["near_cross_split"] == 1
    assert report["review_pairs"] == [[0, 1]]
    assert report["review_pairs_omitted"] == 0


@pytest.mark.parametrize(
    "fen", ["bad", "8/8/8/8/8/8/8/8 w - - 0 1", chess.STARTING_BOARD_FEN]
)
def test_fen(fen):
    with pytest.raises(ValueError):
        checked(fen)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(profile="bad"),
        dict(strategy="bad"),
        dict(resolutions=[333]),
        dict(quotas={"empty": 0}),
        dict(quotas={"bad": 42}),
        dict(attempts=0),
    ],
)
def test_bad_plan(kwargs):
    with pytest.raises(ValueError):
        Plan(**kwargs)
    with pytest.raises(ValueError):
        category(True)
    assert len(CLASSES) == 13
