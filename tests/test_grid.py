"""Pixel-level invariants and reversible coordinate systems."""

from dataclasses import replace

import numpy as np
import pytest

from chessvision.grid import GridConfig, GridExtractor, Orientation
from chessvision.grid.coordinate_mapper import CoordinateMapper, algebraic, indices
from chessvision.grid.grid_extractor import boundaries
from chessvision.grid.grid_validator import reconstruct, validate_grid
from chessvision.grid.square_processor import batch, process


@pytest.mark.parametrize(
    "w,h",
    [
        (8, 8),
        (100, 100),
        (497, 497),
        (641, 641),
        (800, 800),
        (803, 803),
        (803, 797),
        (9, 17),
    ],
)
def test_exact_partition(w, h):
    image = np.random.default_rng(56).integers(
        0, 256, (h + 7, w + 4, 3), dtype=np.uint8
    )
    original = image.copy()
    grid = GridExtractor().extract(
        image, (4, 7, w, h), frame_id="17", screen_origin=(-1200, -60), confidence=0.86
    )
    assert len(grid.squares) == 64
    assert len(set(s.algebraic for s in grid.squares)) == 64
    for dimension, edges in [(w, grid.geometry.xs), (h, grid.geometry.ys)]:
        assert len(edges) == 9 and edges[0] == 0 and edges[-1] == dimension
        assert min(np.diff(edges)) >= 1 and np.ptp(np.diff(edges)) <= 1
    coverage = np.zeros((h, w), np.uint8)
    for s in grid.squares:
        x, y, width, height = s.board_box
        coverage[y : y + height, x : x + width] += 1
        assert s.screen_box == (x + 4 - 1200, y + 7 - 60, width, height)
        assert s.frame_id == "17" and np.shares_memory(s.image, grid.board)
        assert s.center == (x + 4 + width / 2, y + 7 + height / 2)
        assert not s.image.flags.writeable
        assert "statistics" not in vars(s)
    assert np.all(coverage == 1)
    np.testing.assert_array_equal(image, original)
    image.fill(0)
    np.testing.assert_array_equal(reconstruct(grid), original[7:, 4:])
    validate_grid(grid)
    again = GridExtractor().extract(image, (4, 7, w, h))
    assert again.geometry is grid.geometry and not again.board.any()
    assert not np.shares_memory(again.board, grid.board)
    assert again.frame_id != grid.frame_id


@pytest.mark.parametrize("side", list(Orientation))
def test_coordinates(side):
    image = np.arange(100 * 101 * 3, dtype=np.uint8).reshape(100, 101, 3)
    grid = GridExtractor(GridConfig(orientation=side)).extract(image)
    mapper = CoordinateMapper(
        grid.geometry, (101, 100), (63, 59), (-1400, -240), (50, 40)
    )
    xs, ys = mapper.preview_edges()
    for i, s in enumerate(grid.squares):
        r, c = divmod(i, 8)
        expected = (
            f"{'abcdefgh'[c]}{8 - r}"
            if side == Orientation.WHITE_BOTTOM
            else f"{'hgfedcba'[c]}{r + 1}"
        )
        assert s.algebraic == expected and indices(expected, side) == (r, c)
        assert mapper.hit(xs[c], ys[r]) == i
        assert mapper.hit(xs[c + 1] - 1, ys[r + 1] - 1) == i
        assert mapper.frame_to_screen(s.center) == (
            s.center[0] - 1350,
            s.center[1] - 200,
        )
        for forward, inverse in [
            (mapper.frame_to_screen, mapper.screen_to_frame),
            (mapper.frame_to_preview, mapper.preview_to_frame),
            (mapper.frame_to_capture, mapper.capture_to_frame),
            (mapper.frame_to_board, mapper.board_to_frame),
        ]:
            assert inverse(forward(s.center)) == pytest.approx(s.center)
    assert mapper.hit(-1, 0) is None and mapper.hit(63, 59) is None
    np.testing.assert_array_equal(grid.board, image)


def test_invalid_geometry():
    a = np.zeros((12, 12, 3), np.uint8)
    for box in [(0, 0, 7, 8), (-1, 0, 8, 8), (5, 0, 8, 8), (0, 0, 8.0, 8), (0, 3, 2)]:
        with pytest.raises(ValueError):
            GridExtractor().extract(a, box)
    with pytest.raises(ValueError):
        GridExtractor().extract(a, screen_origin=(0, False))
    with pytest.raises(ValueError):
        GridExtractor().extract(a, confidence=1.01)
    with pytest.raises(ValueError):
        GridExtractor().extract(a, frame_id="")
    with pytest.raises(ValueError):
        GridExtractor(GridConfig(inner_margin=1)).extract(a)
    with pytest.raises(ValueError):
        CoordinateMapper(GridExtractor().extract(a).geometry, (12, 12), (0, 0))
    with pytest.raises(ValueError):
        indices("i9", Orientation.WHITE_BOTTOM)
    with pytest.raises(ValueError):
        algebraic(-1, 1, Orientation.BLACK_BOTTOM)
    assert boundaries(803) == (0, 100, 201, 301, 402, 502, 602, 703, 803)


@pytest.mark.parametrize(
    "bad",
    [
        {"size": 50},
        {"inner_margin": -1},
        {"labels": "yes"},
        {"directory": ""},
        {"orientation": "auto"},
        {"unknown": 0},
        {"export_standardized": 1},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        GridConfig.from_mapping(bad)


def test_validator_detects_missing_overlap_and_content():
    g = GridExtractor().extract(np.zeros((80, 80, 3), np.uint8))
    first = g.squares[0]
    with pytest.raises(ValueError, match="64"):
        validate_grid(replace(g, squares=g.squares[:-1]))
    for width in (9, 11):
        faulty = replace(first, board_box=(0, 0, width, 10))
        with pytest.raises(ValueError, match="overlap"):
            validate_grid(replace(g, squares=(faulty, *g.squares[1:])))
    with pytest.raises(ValueError, match="coordinate"):
        faulty = replace(first, algebraic="b8")
        validate_grid(replace(g, squares=(faulty, *g.squares[1:])))
    with pytest.raises(ValueError, match="reconstruction"):
        faulty = replace(first, image=np.ones_like(first.image))
        validate_grid(replace(g, squares=(faulty, *g.squares[1:])))
    with pytest.raises(ValueError, match="boundaries"):
        validate_grid(replace(g, geometry=replace(g.geometry, xs=tuple(range(9)))))


@pytest.mark.parametrize("size", [32, 48, 64, 96, 128])
def test_preprocessing(size):
    image = np.full((641, 641, 3), [0, 128, 255], np.uint8)
    grid = GridExtractor(GridConfig(size=size)).extract(image)
    image.fill(5)
    cell = grid.squares[0]
    tensor = batch(grid)
    assert tensor.dtype == np.float32 and tensor.shape == (64, size, size, 3)
    assert tensor.min() == 0 and tensor.max() == 1
    np.testing.assert_array_equal(cell.normalized, tensor[0])
    assert tensor[0, 0, 0].tolist() == pytest.approx([1, 128 / 255, 0])
    channels = batch(grid, layout="CHW")
    assert channels.flags.c_contiguous and channels.shape == (64, 3, size, size)
    np.testing.assert_array_equal(tensor.transpose(0, 3, 1, 2), channels)
    assert batch(grid, mode="gray").shape == (64, size, size)
    assert batch(grid, mode="gray", layout="CHW").shape == (64, 1, size, size)
    np.testing.assert_array_equal(
        batch(grid, mode="rgb")[0], process(cell.image, grid.config, mode="rgb")
    )
    np.testing.assert_array_equal(
        batch(grid, mode="bgr", layout="CHW")[0],
        process(cell.image, grid.config, mode="bgr", layout="CHW"),
    )
    assert process(cell.image, mode="rgb")[0, 0].tolist() == [255, 128, 0]
    assert cell.statistics["mean_bgr"] == pytest.approx([0, 128, 255])
    assert cell.statistics["std_gray"] == pytest.approx(0, abs=1e-5)
    assert cell.statistics["mean_gray"] == 151
    tensor.fill(0)
    assert cell.image[0, 0, 2] == 255


def test_margin_and_invalid_processing():
    a = np.full((8, 8, 3), 255, np.uint8)
    a[1:-1, 1:-1] = 40
    b = process(a, GridConfig(inner_margin=1), mode="bgr", resize=False)
    assert b.shape == (6, 6, 3) and (b == 40).all()
    b.fill(0)
    assert a.min() == 40
    for values in (
        dict(mode="bad"),
        dict(layout="bad"),
        dict(config=GridConfig(inner_margin=4)),
    ):
        with pytest.raises(ValueError):
            process(a, **values)
