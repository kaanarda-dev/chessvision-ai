"""Phase 8.2 artwork, matched dataset, metrics and statistics without PyTorch."""

import shutil
from collections import Counter
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from chessvision import cli
from chessvision.dataset import manifest as io
from chessvision.dataset import piece_assets, themes
from chessvision.dataset.board_renderer import recipe_for, render
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.models import Plan, Recipe
from chessvision.dataset.position_generator import checked, generate
from chessvision.evaluation import artwork, generation, metrics, uncertainty
from chessvision.evaluation import cli as styles_cli
from chessvision.evaluation.analysis import confusion_groups, top_confusions
from chessvision.evaluation.board_view import (
    confidence_board,
    frames,
    predicted_board,
)

SYMBOLS = "PNBRQKpnbrqk"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    return generation.build(tmp_path_factory.mktemp("styles"), seed=7, count=8)


# Artwork


def test_new_names_never_reach_training_data():
    assert not set(artwork.NEW_STYLES) & set(piece_assets.STYLES)
    assert not set(artwork.NEW_THEMES) & set(themes.THEMES)
    assert len(piece_assets.STYLES) == 5 and len(themes.THEMES) == 10
    drawn = [recipe_for(Plan(), i, "train") for i in range(300)]
    assert {r.style for r in drawn} == set(piece_assets.STYLES)
    assert {r.theme for r in drawn} == set(themes.THEMES)
    with pytest.raises(ValueError, match="rendering parameters"):
        render(checked(START), Recipe("garden", "monolith", 512, "white"))


@pytest.mark.parametrize("style", artwork.NEW_STYLES)
def test_new_style_has_twelve_different_complete_drawings(style):
    images = [artwork.sprite(s, style) for s in SYMBOLS]
    assert len({i.tobytes() for i in images}) == 12
    for image in images:
        assert image.shape == (400, 400, 4) and image.dtype == np.uint8
        x, y, w, h = cv2.boundingRect(image[:, :, 3].copy())
        assert min(x, y) > 0 and max(x + w, y + h) < 400
        assert (image[:, :, :3][image[:, :, 3] == 0] == 0).all()


def _iou(a, b):
    a, b = (x[:, :, 3] > 0 for x in (a, b))
    return (a & b).sum() / (a | b).sum()


def test_new_silhouettes_are_not_copies_of_known_ones():
    for style in artwork.NEW_STYLES:
        overlap = [
            max(
                _iou(artwork.sprite(s, style), artwork.sprite(s, other))
                for other in artwork.ALL_STYLES
                if other != style
            )
            for s in "PNBRQK"
        ]
        assert max(overlap) < 0.95 and np.mean(overlap) < 0.85


def test_known_artwork_is_passed_through_unchanged():
    assert np.array_equal(
        artwork.sprite("Q", "regent"), piece_assets.sprite("Q", "regent")
    )
    assert np.array_equal(
        artwork.surface("walnut", 512, 3), themes.surface("walnut", 512, 3)
    )
    recipe = Recipe("walnut", "regent", 512, "white", material_seed=5)
    a = render(checked(START), recipe)
    b = render(checked(START), recipe, artwork.Artwork)
    assert np.array_equal(a.image, b.image) and a.symbols == b.symbols


def test_unknown_symbol_is_rejected():
    with pytest.raises(ValueError, match="symbol"):
        artwork.sprite("x", "signal")


@pytest.mark.parametrize("theme", artwork.NEW_THEMES)
def test_new_theme_is_seeded_and_keeps_a_visible_checkerboard(theme):
    a, b = (artwork.surface(theme, 512, 4) for _ in "ab")
    assert np.array_equal(a, b) and a.shape == (512, 512, 3)
    light, dark = a[:64, :64].mean(), a[:64, 64:128].mean()
    assert light - dark > 15
    known = [np.array(v[:2], float) for v in themes.THEMES.values()]
    colors = np.array(artwork.NEW_THEMES[theme][:2], float)
    assert min(np.linalg.norm(colors - k) for k in known) > 40


@pytest.mark.parametrize("theme", artwork.NEW_THEMES)
@pytest.mark.parametrize("style", artwork.NEW_STYLES)
def test_every_new_combination_renders_visible_pieces(style, theme):
    recipe = Recipe(theme, style, 512, "black", 6, True, 0.96, 0.03, -0.03)
    view = render(checked(START), recipe, artwork.Artwork)
    assert view.box == (6, 6, 512, 512)
    assert min(c for c, s in zip(view.coverage, view.symbols, strict=True) if s) > 0.06


# Design and isolation


def test_design_is_balanced_over_styles_themes_and_categories():
    plan = generation.design(820, 200)
    for style in ("known_style", "unseen_style"):
        for theme, cells in (("known_theme", 50), ("unseen_theme", 25)):
            count = Counter((r[style], r[theme]) for r in plan)
            assert len(count) == cells and set(count.values()) == {200 // cells}
    for c in range(4):
        part = plan[50 * c : 50 * c + 50]
        assert set(Counter(r["unseen_style"] for r in part).values()) == {10}
        assert set(Counter(r["known_theme"] for r in part).values()) == {5}
        assert set(Counter(r["shared"]["orientation"] for r in part).values()) == {25}
        assert set(Counter(r["shared"]["resolution"] for r in part).values()) == {10}
    assert plan == generation.design(820, 200) != generation.design(821, 200)


def test_domains_differ_only_in_style_and_theme():
    row = generation.design(1, 8)[3]
    recipes = {d: asdict(generation.recipe(row, d)) for d in generation.DOMAINS}
    assert recipes["D1"]["style"] == recipes["D3"]["style"] in piece_assets.STYLES
    assert recipes["D2"]["style"] == recipes["D4"]["style"] in artwork.NEW_STYLES
    assert recipes["D1"]["theme"] == recipes["D2"]["theme"] in themes.THEMES
    assert recipes["D3"]["theme"] == recipes["D4"]["theme"] in artwork.NEW_THEMES
    rest = [
        {k: v for k, v in r.items() if k not in ("style", "theme")}
        for r in recipes.values()
    ]
    assert all(r == rest[0] for r in rest)


def test_used_games_and_positions_are_skipped():
    free = generation.select_positions(3, 8, set(), set())
    games = {free[0]["game_id"]}
    positions = {free[-1]["position_id"]}
    again = generation.select_positions(3, 8, games, positions)
    assert not games & {s["game_id"] for s in again}
    assert not positions & {s["position_id"] for s in again}
    assert Counter(s["category"] for s in again) == dict.fromkeys(
        generation.CATEGORIES, 2
    )
    with pytest.raises(ValueError, match="multiple of four"):
        generation.select_positions(3, 6, set(), set())


def test_impossible_quota_is_reported(monkeypatch):
    start = generate(0, 1)
    monkeypatch.setattr(generation, "generate", lambda i, s: start)
    with pytest.raises(ValueError, match="Not enough"):
        generation.select_positions(1, 4, set(), set())


# Frozen dataset


def test_frozen_dataset_is_complete_and_valid(frozen):
    result = generation.validate(frozen)
    assert result["verified"] and result["boards"] == 32 and result["squares"] == 2048
    summary = io.read(frozen / "reports/summary.json")
    assert summary["source_games"] == summary["unique_positions"] == 8
    for domain in summary["domains"].values():
        assert domain["squares"] == 512
        assert domain["unique_images"] <= domain["squares"]
    assert sum(summary["classes_per_domain"].values()) == 512


def test_matched_squares_share_position_and_label(frozen):
    rows = io.rows(frozen / "manifests/squares.jsonl")
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], []).append(r)
    assert len({r["sample_id"] for r in rows}) == len(rows)
    for group in pairs.values():
        assert [r["domain"] for r in group] == list(generation.DOMAINS)
        assert len({(r["class_id"], r["coordinate"], r["index"]) for r in group}) == 1


def test_labels_match_the_fen(frozen):
    images, labels, boards = generation.load(frozen, "D4")
    assert images.shape == (8, 64, 64, 64, 3) and images.dtype == np.uint8
    for b, row in zip(boards, labels, strict=True):
        position = checked(b["fen"])
        flip = 56 if b["recipe"]["orientation"] == "white" else 7
        for index, c in enumerate(row):
            piece = position.piece_at(index ^ flip)
            assert CLASSES[c].symbol == (piece.symbol() if piece else None)


def test_same_seed_gives_the_same_bytes(frozen, tmp_path):
    again = generation.build(tmp_path, seed=7, count=8)
    assert (
        generation.open_frozen(again)["signature"]
        == (generation.open_frozen(frozen)["signature"])
    )


def test_overlap_with_an_earlier_dataset_is_rejected(frozen, tmp_path):
    folder = tmp_path / "earlier/manifests"
    folder.mkdir(parents=True)
    io.write_rows(
        folder / "sources.jsonl", io.rows(frozen / "manifests/positions.jsonl")[:1]
    )
    with pytest.raises(ValueError, match="already used"):
        generation.validate(frozen, [tmp_path / "earlier"])


def test_changes_after_freezing_are_detected(frozen, tmp_path, monkeypatch):
    copy = tmp_path / "copy"
    shutil.copytree(frozen, copy)
    path = copy / "manifests/squares.jsonl"
    before = path.read_bytes()
    path.write_bytes(before.replace(b'"class_id": 1,', b'"class_id": 2,', 1))
    with pytest.raises(ValueError, match="manifests changed"):
        generation.open_frozen(copy)
    path.write_bytes(before)
    generation.open_frozen(copy)
    image = next((copy / "boards/D1").glob("*.png"))
    image.write_bytes(image.read_bytes() + b"x")
    with pytest.raises(ValueError, match="images changed"):
        generation.open_frozen(copy)
    with pytest.raises(ValueError, match="Not a frozen"):
        generation.open_frozen(tmp_path)
    monkeypatch.setattr(artwork, "fingerprint", lambda: "other")
    with pytest.raises(ValueError, match="Artwork changed"):
        generation.validate(frozen)


def test_sheet_round_trip():
    squares = np.random.default_rng(0).integers(0, 256, (64, 64, 64, 3), np.uint8)
    sheet = generation.sheet(squares)
    assert np.array_equal(sheet[:64, 64:128], squares[1])
    assert np.array_equal(generation.unsheet(sheet), squares)


# Metrics


def one_hot(predicted, confidence=0.9):
    p = np.full((*predicted.shape, 13), (1 - confidence) / 12)
    np.put_along_axis(p, predicted[..., None], confidence, -1)
    return p


def example():
    """Two boards. The second one has three known errors."""
    labels = np.zeros((2, 64), np.int64)
    labels[:, :4] = 1, 6, 7, 12
    predicted = labels.copy()
    predicted[1, 0], predicted[1, 1], predicted[1, 10] = 7, 0, 3
    return labels, predicted


def test_piece_type_and_color_are_separate():
    assert metrics.piece_type(range(13)).tolist() == [0, *range(1, 7), *range(1, 7)]
    assert metrics.color(range(13)).tolist() == [0, *[1] * 6, *[2] * 6]


def test_square_metrics_by_hand():
    s = metrics.square_metrics(*example())
    assert s["accuracy"] == 125 / 128
    assert s["empty_accuracy"] == 119 / 120
    assert s["occupied_accuracy"] == 6 / 8
    assert s["white_accuracy"] == 2 / 4 and s["black_accuracy"] == 1
    assert s["piece_type_accuracy"] == 7 / 8
    assert s["piece_color_accuracy"] == 6 / 8
    assert s["occupancy_accuracy"] == 126 / 128
    assert s["errors"] == 3 and s["occupied_errors"] == 2


def test_frequent_empty_squares_do_not_hide_missed_pieces():
    labels = np.zeros((1, 64), np.int64)
    labels[0, :4] = 5
    s = metrics.square_metrics(labels, np.zeros_like(labels))
    assert s["accuracy"] > 0.93 and s["occupied_accuracy"] == 0


def test_board_metrics_count_complete_boards():
    b = metrics.board_metrics(*example())
    assert b["exact"] == 1 and b["exact_accuracy"] == 0.5
    assert b["three_or_more"] == 0.5 and b["one_error"] == b["two_errors"] == 0
    assert (b["mean_errors"], b["median_errors"], b["max_errors"]) == (1.5, 1.5, 3)
    assert b["all_occupied_correct"] == 0.5
    assert sum(b["histogram"]) == 2 and b["histogram"][3] == 1


def test_confidence_metrics_by_hand():
    labels, predicted = example()
    c = metrics.confidence_metrics(labels, one_hot(predicted, 0.92))
    accuracy = 125 / 128
    assert c["ece"] == pytest.approx(abs(accuracy - 0.92))
    rest = 0.08 / 12
    good = 0.08**2 + 12 * rest**2
    bad = 0.92**2 + (1 - rest) ** 2 + 11 * rest**2
    assert c["brier"] == pytest.approx((125 * good + 3 * bad) / 128)
    entropy = -(0.92 * np.log(0.92) + 0.08 * np.log(rest))
    assert c["mean_entropy"] == pytest.approx(entropy)
    assert c["mean_margin"] == pytest.approx(0.92 - rest)
    assert [h["errors"] for h in c["high_confidence"]] == [3, 3, 0, 0]
    assert c["high_confidence"][3]["error_rate"] is None


def test_no_errors_give_undefined_confidence_not_zero():
    labels, _ = example()
    c = metrics.confidence_metrics(labels, one_hot(labels, 1.0))
    assert c["mean_confidence_incorrect"] is None
    assert c["ece"] == c["brier"] == c["mean_entropy"] == 0
    assert c["reliability"][-1]["count"] == labels.size


def test_reliability_bins_cover_every_square_once():
    table = metrics.reliability([0.0, 0.1, 0.5, 1.0], [1, 0, 1, 1], bins=10)
    assert sum(r["count"] for r in table) == 4 and len(table) == 10
    assert table[4]["count"] == 1 and table[9]["accuracy"] == 1


def test_invalid_outputs_are_rejected():
    labels, _ = example()
    p = one_hot(labels)
    for bad in (p[:, :10], p * 2, np.where(p > 0.5, np.nan, p)):
        with pytest.raises(ValueError, match="Expected"):
            metrics.evaluate(labels, bad, np.zeros(labels.shape))
    m = metrics.evaluate(labels, p, np.ones(labels.shape))
    assert m["loss"] == m["occupied_loss"] == 1


# Statistics


def simulated(rng, error, n=30):
    labels = rng.integers(0, 13, (n, 64))
    wrong = rng.random(labels.shape) < error
    predicted = np.where(wrong, (labels + 1) % 13, labels)
    return labels, one_hot(predicted, 0.8)


def test_bootstrap_matches_direct_metrics_and_is_seeded():
    rng = np.random.default_rng(5)
    labels, p = simulated(rng, 0.02)
    results = {"A": {d: (labels, p) for d in generation.DOMAINS}}
    a, b = (uncertainty.bootstrap(results, 3, 300) for _ in "ab")
    assert a == b
    m = metrics.evaluate(labels, p, np.zeros(labels.shape))
    cell = a["cells"]["A/D4"]
    assert cell["macro_f1"]["value"] == pytest.approx(m["squares"]["macro_f1"])
    assert cell["ece"]["value"] == pytest.approx(m["confidence"]["ece"])
    assert cell["exact_accuracy"]["value"] == m["boards"]["exact_accuracy"]
    low, high = cell["accuracy"]["interval"]
    assert low < cell["accuracy"]["value"] < high


def test_identical_models_have_exactly_zero_paired_difference():
    labels, p = simulated(np.random.default_rng(1), 0.1)
    cells = {d: (labels, p) for d in generation.DOMAINS}
    out = uncertainty.bootstrap({"A": cells, "B": cells}, 1, 200)
    for entry in out["model_differences"]["B-A/D2"].values():
        assert entry["value"] == 0 and entry["interval"] == [0, 0]


def test_unpaired_results_are_rejected():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="identical positions"):
        uncertainty.bootstrap(
            {"A": {"D1": simulated(rng, 0.1), "D2": simulated(rng, 0.1, 20)}}, 1, 10
        )


def test_sign_test_is_exact():
    first, second = [1, 1, 1, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1]
    assert uncertainty.sign_test(first, second) == dict(
        only_first=5, only_second=0, p_value=0.0625
    )
    assert uncertainty.sign_test(first, first)["p_value"] == 1


def test_small_sample_interval():
    r = uncertainty.small_sample([1, 2, 3, 4, 5])
    assert r["mean"] == 3
    assert r["high"] - 3 == pytest.approx(2.776 * np.sqrt(2.5 / 5))
    with pytest.raises(ValueError, match="units"):
        uncertainty.small_sample([1])


# Errors and pictures


def test_confusion_groups():
    ids = {c.name: c.id for c in CLASSES}
    pairs = (
        ("white_king", "white_queen"),
        ("black_pawn", "black_bishop"),
        ("white_rook", "black_pawn"),
        ("white_knight", "white_bishop"),
        ("white_pawn", "black_pawn"),
        ("black_rook", "empty"),
        ("empty", "white_pawn"),
        ("white_king", "white_king"),
    )
    y, z = zip(*((ids[a], ids[b]) for a, b in pairs), strict=True)
    groups = confusion_groups(y, z)
    assert groups.pop("all") == 7 and groups.pop("white_black") == 2
    assert set(groups.values()) == {1}
    top = top_confusions([1, 1, 1, 2], [7, 7, 1, 2])
    assert top == [
        dict(true="white_pawn", predicted="black_pawn", count=2, share_of_class=2 / 3)
    ]


def test_predicted_board_draws_raw_illegal_predictions(frozen):
    board = io.rows(frozen / "manifests/boards.jsonl")[3]
    ids = np.full(64, 6)
    image = predicted_board(ids, board, 256)
    assert image.shape == (256, 256, 3)
    empty = predicted_board(np.zeros(64, int), board, 256)
    assert (image != empty).any()
    wrong = np.zeros(64, bool)
    wrong[9] = True
    marked = frames(image, wrong, wrong, selected=0)
    assert np.array_equal(marked[128:], image[128:])
    assert (marked[32:64, 32:64] != image[32:64, 32:64]).any()
    shades = confidence_board(np.linspace(1 / 13, 1, 64), wrong, 256)
    assert shades[2, 2].mean() > shades[-2, -2].mean()


# Command line


def test_generate_and_validate_commands(tmp_path, capsys, monkeypatch):
    pytest.importorskip("matplotlib")
    from chessvision.evaluation import reporting

    monkeypatch.setattr(reporting, "design_galleries", lambda folder: [])
    monkeypatch.setattr(styles_cli, "earlier_datasets", lambda: [])
    base = ["evaluate", "styles", "--output", str(tmp_path / "out")]
    assert cli.main([*base, "--validate"]) == 1
    assert "Use --generate" in capsys.readouterr().err
    assert cli.main([*base, "--generate", "--positions", "4", "--seed", "3"]) == 0
    root = generation.datasets(tmp_path / "out")[0]
    assert str(root) in capsys.readouterr().out
    assert cli.main([*base, "--validate", "--dataset", root.name]) == 0
    assert '"verified": true' in capsys.readouterr().out
    assert cli.main([*base, "--validate", "--dataset", "missing"]) == 1
    assert cli.main([*base, "--generate", "--seed", "-1"]) == 1
    inside = ["evaluate", "styles", "--validate", "--output", str(root / "x")]
    assert cli.main(inside) == 1


def test_earlier_datasets_lists_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "default_root", lambda: tmp_path)
    (tmp_path / "v1/manifests").mkdir(parents=True)
    (tmp_path / "v1/manifests/sources.jsonl").write_text("", encoding="utf8")
    assert styles_cli.earlier_datasets() == [tmp_path / "v1"]
    assert generation.default_evaluations() == tmp_path.parent / "evaluations"


def test_one_mode_is_required():
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "styles"])
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "styles", "--run", "--report"])


def test_design_galleries(tmp_path):
    pytest.importorskip("matplotlib")
    from chessvision.evaluation.reporting import design_galleries

    paths = design_galleries(tmp_path)
    assert len(paths) == 5 and all(p.stat().st_size > 5000 for p in paths)
