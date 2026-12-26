"""Reference analysis, positions, storage, splits and export."""

import json

import chess
import chess.pgn
import cv2
import numpy as np
import pytest
from specialist_fixture import MARK, add, screenshot

from chessvision.cli import main
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.evaluation.board_view import square_at
from chessvision.specialist import (
    baseline,
    coverage,
    export,
    positions,
    reference,
    rendering,
)
from chessvision.specialist import squares as px
from chessvision.specialist.settings import Augmentation, Settings, load_settings
from chessvision.specialist.store import Store
from chessvision.specialist.training_data import SpecialistData

PLAN = positions.plan()
TRAIN = [r for r in PLAN if r["purpose"] == "training"]
FINAL = [r for r in PLAN if r["purpose"] == "final"]
START = TRAIN[0]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "specialist")


@pytest.fixture(scope="module")
def filled(tmp_path_factory):
    """A small complete collection, shared by read-only tests."""
    found = Store(tmp_path_factory.mktemp("specialist"))
    a, b = found.open_session(), found.open_session()
    for n, row in enumerate(TRAIN[:9] + TRAIN[21:23] + TRAIN[26:29]):
        add(found, b if n % 2 else a, row, 512 if n % 3 else 640)
    last = found.open_session("final")
    for row in FINAL[:2]:
        add(found, last, row)
    return found


@pytest.fixture(scope="module")
def exported(filled, tmp_path_factory):
    return export.export(filled, tmp_path_factory.mktemp("exports"))


# Positions


def test_plan_is_legal_diverse_and_complete():
    counts = {}
    for r in PLAN:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
        assert positions.legal(r["fen"]).is_valid()
    assert counts == dict(
        start=1,
        opening=5,
        middlegame=10,
        endgame=5,
        black_bottom=5,
        highlighted=5,
        final=10,
    )
    assert positions.missing_pairs([r["fen"] for r in TRAIN]) == []
    assert positions.missing_pairs([r["fen"] for r in FINAL]) == []
    assert all(len(r["highlighted"]) == 2 for r in TRAIN[-5:])
    for key in ("position_id", "game_id"):
        assert not {r[key] for r in TRAIN} & {r[key] for r in FINAL}


def test_plan_files_round_trip(tmp_path):
    info = positions.write_plan(tmp_path)
    assert info["training"] == 31 and info["final"] == 10 and not info["missing"]
    games = positions.read_pgn(tmp_path / "positions.pgn")
    for game, row in zip(games, PLAN, strict=True):
        board = positions.position_at(game, len(game["moves"]))
        assert board.fen() == row["fen"] and game["game_id"] == row["game_id"]
    text = (tmp_path / "toplama_kilavuzu.md").read_text(encoding="utf8")
    assert all(r["fen"] in text for r in PLAN)
    assert io.read(tmp_path / "positions.json") == PLAN


def test_illegal_fen_and_pgn_are_refused(tmp_path):
    for fen in (
        "8/8/8/8/8/8/8/8 w - - 0 1",
        START["fen"].rsplit(" ", 2)[0],
        "k7/8/8/8/8/8/8/KR6 w - - 0",
        "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        "nonsense",
    ):
        with pytest.raises(ValueError, match="FEN refused"):
            positions.legal(fen)
    path = tmp_path / "bad.pgn"
    path.write_text("1. e4 e5 2. Ke4 *", encoding="utf8")
    with pytest.raises(ValueError, match="Illegal move"):
        positions.read_pgn(path)
    path.write_text("", encoding="utf8")
    with pytest.raises(ValueError, match="No game"):
        positions.read_pgn(path)
    path.write_bytes(b"\xef\xbb\xbf1. e4 e5 *")
    game = positions.read_pgn(path)[0]
    with pytest.raises(ValueError, match="Ply"):
        positions.position_at(game, 3)


# Labels and pixels


@pytest.mark.parametrize("side", ["white", "black"])
def test_labels_follow_fen_and_orientation(side):
    fen = TRAIN[7]["fen"]
    image, box = screenshot(fen, side)
    cells, board = px.cut(image, box, side), chess.Board(fen)
    labels = px.board_labels(board.board_fen(), side)
    for i, (s, name) in enumerate(zip(cells, labels, strict=True)):
        assert s.algebraic == chess.square_name(square_at(i, side))
        piece = board.piece_at(chess.parse_square(s.algebraic))
        expected = next(
            c.name for c in CLASSES if c.symbol == (piece.symbol() if piece else None)
        )
        assert name == expected
        light = chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[square_at(i, side)]
        assert px.tone(s.algebraic) == ("light" if light else "dark")
    assert px.suspicious(cells, labels) == {}


def test_wrong_labels_and_side_are_flagged():
    image, box = screenshot(START["fen"])
    cells = px.cut(image, box, "white")
    labels = px.board_labels(START["fen"].split()[0], "white")
    labels[0], labels[20], labels[63] = "empty", "white_pawn", "black_rook"
    assert px.suspicious(cells, labels) == {
        "a8": "piece visible",
        "e6": "looks empty",
        "h1": "wrong piece color",
    }
    flipped = px.board_labels(START["fen"].split()[0], "black")
    assert len(px.suspicious(cells, flipped)) == 32


def test_highlights_are_measured():
    row = TRAIN[-1]
    image, box = screenshot(row["fen"], marked=row["highlighted"])
    assert px.highlighted(px.cut(image, box, "white")) == row["highlighted"]
    plain, _ = screenshot(row["fen"])
    assert px.highlighted(px.cut(plain, box, "white")) == []


def test_matte_reproduces_both_backgrounds():
    image, box = screenshot(START["fen"], size=640)
    cells = {s.algebraic: s.image for s in px.cut(image, box, "white")}
    light, dark = cells["h1"], cells["a1"]
    rgba = px.matte(light, dark)
    for source in (light, dark):
        again = px.place(rgba, px.background(source)).astype(int)
        assert np.abs(again - source).mean() < 1
    assert rgba[2, 2, 3] == 0 and rgba[40, 40, 3] == 255
    assert px.matte(light, light) is None
    assert px.matte(light, dark[:-1]) is None
    noise = np.random.default_rng(1).integers(0, 255, light.shape, np.uint8)
    noise[:14], noise[-14:] = 0, 0
    assert px.matte(light, noise) is None


# Reference


def test_reference_analysis(tmp_path):
    image, box = screenshot(START["fen"], size=744, margin=9)
    source = tmp_path / "Başvuru görüntüsü.png"
    source.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    root = tmp_path / "out"
    result = reference.run(root, source)
    assert result["box"] == list(box) and result["square_sizes"] == [(93, 93)]
    assert result["missing_classes"] == [] and result["highlighted"] == []
    assert set(result["single_tone"]) == {
        "white_king",
        "white_queen",
        "black_king",
        "black_queen",
    }
    assert result["classes"]["empty"]["samples"] == 32
    assert result["square_colors_rgb"]["light"]["mean"] == [234, 232, 204]
    assert result["classes"]["black_rook"]["contrast"]["light"] < 0
    assert "white_rook" in result["exact_mattes"]
    assert (root / "reference" / result["copy"]).read_bytes() == source.read_bytes()
    assert len(list((root / "reference/squares").glob("*/*.png"))) == 64
    assert (root / "reference/gallery.png").is_file()
    assert reference.run(root, source)["sha256"] == result["sha256"]
    # The original must stay complete, a cropped board is refused.
    with pytest.raises(ValueError, match="cut off"):
        reference.analyze(image[14:, 14:])


def test_reference_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "default_reference", lambda: tmp_path)
    with pytest.raises(ValueError, match="missing"):
        reference.find()
    (tmp_path / "other.png").write_bytes(b"x")
    assert reference.find().name == "other.png"
    (tmp_path / "second.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="missing"):
        reference.find()


# Storage


def test_accept_stores_everything_once(store):
    session = store.open_session(note="ilk oturum")
    image, box = screenshot(START["fen"])
    raw = cv2.imencode(".png", image)[1].tobytes()
    row = add(store, session, START, raw=raw)
    assert row["id"] == "board_0001" and row["status"] == "verified"
    assert (store.root / row["raw_path"]).read_bytes() == raw
    assert len(list((store.root / row["samples_path"]).iterdir())) == 64
    assert len(row["square_boxes"]) == 64 and row["board_size"] == [512, 512]
    assert store.session(session["id"])["note"] == "ilk oturum"
    assert store.validate() == dict(
        valid=True, boards=1, problems=[], label_conflicts=[]
    )
    with pytest.raises(ValueError, match="Exact duplicate of board_0001"):
        add(store, session, START)
    with pytest.raises(ValueError, match="overwrite"):
        from chessvision.specialist.store import frozen_write

        frozen_write(store.root / row["raw_path"], b"other")


def test_refusals_write_nothing(store):
    session = store.open_session()
    image, box = screenshot(START["fen"])

    def attempt(**changes):
        values = dict(image=image, box=box, fen=START["fen"], orientation="white")
        values |= changes
        reviewer = values.pop("reviewer", "tester")
        store.accept(**values, session=session, reviewer=reviewer)

    for changes, message in (
        (dict(fen="8/8/8/8/8/8/8/8 w - - 0 1"), "FEN refused"),
        (dict(orientation="left"), "Orientation"),
        (dict(box=(20, 20, 512, 512)), "cut off"),
        (dict(box=(8, 8, 100, 100)), "192"),
        (dict(box=(8, 8, 512, 480)), "square"),
        (dict(category="blitz"), "category"),
        (dict(reviewer=""), "reviewer"),
        (dict(raw=cv2.imencode(".png", image[::-1])[1].tobytes()), "differ"),
        (dict(replaces="board_0009"), "Unknown board"),
    ):
        with pytest.raises(ValueError, match=message):
            attempt(**changes)
    assert store.boards() == [] and store.events() == []
    with pytest.raises(ValueError, match="Purpose"):
        store.open_session("test")
    with pytest.raises(ValueError, match="Unknown session"):
        store.session("../x")


def test_undo_and_revision_keep_every_file(store):
    session = store.open_session()
    first = add(store, session, TRAIN[1])
    image, box = screenshot(TRAIN[1]["fen"])
    second = store.accept(
        image,
        box,
        TRAIN[1]["fen"],
        "white",
        session,
        reviewer="tester",
        category="middlegame",
        replaces=first["id"],
    )
    assert second["id"] == first["id"] and second["revision"] == 2
    assert [r["category"] for r in store.boards()] == ["middlegame"]
    assert store.undo(session)["revision"] == 2
    assert store.boards()[0]["revision"] == 1
    assert store.undo(session)["revision"] == 1
    assert store.boards() == [] and store.undo(session) is None
    assert (store.root / first["board_path"]).is_file()
    assert (store.root / second["board_path"]).is_file()
    # Names are never used again and other sessions are out of reach.
    third = add(store, session, TRAIN[1])
    assert third["id"] == "board_0002"
    assert store.undo(store.open_session()) is None


def test_interrupted_acceptance_does_not_block(store):
    session = store.open_session()
    path = store.root / "verified_boards/board_0001_r1.png"
    path.write_bytes(b"partial")
    assert add(store, session, START)["id"] == "board_0002"
    assert store.validate()["valid"]


def test_final_positions_are_isolated(store):
    training, final = store.open_session(), store.open_session("final")
    add(store, training, TRAIN[1])
    with pytest.raises(ValueError, match="Position already used for training"):
        add(store, final, TRAIN[1], size=640)
    with pytest.raises(ValueError, match="reserved for training"):
        add(store, final, START)
    with pytest.raises(ValueError, match="Game already used"):
        add(store, final, TRAIN[2], game_id=TRAIN[1]["game_id"])
    add(store, final, FINAL[0])
    with pytest.raises(ValueError, match="already used for final"):
        add(store, training, FINAL[0], size=640)
    with pytest.raises(ValueError, match="purpose"):
        add(store, final, TRAIN[1], replaces="board_0001")


def test_near_duplicate_is_reported(store):
    session = store.open_session()
    add(store, session, START)
    image, box = screenshot(START["fen"])
    image[200, 200] += 3
    row = store.accept(image, box, START["fen"], "white", session, reviewer="t")
    assert row["notes"] == ["Near duplicate of board_0001"]


def test_validate_finds_changes(store):
    session = store.open_session()
    row = add(store, session, START)
    square = next((store.root / row["samples_path"]).glob("e1_*.png"))
    data = square.read_bytes()
    square.write_bytes(cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))[1])
    assert "square e1 differs" in store.validate()["problems"][0]
    square.write_bytes(data)
    raw = store.root / row["raw_path"]
    raw.write_bytes(raw.read_bytes() + b"x")
    assert "original image changed" in store.validate()["problems"][0]
    record = store.root / "manifests/boards/board_0001_r1.json"
    record.write_text(record.read_text(encoding="utf8") + " ", encoding="utf8")
    assert store.validate()["problems"] == ["board_0001_r1: record changed"]
    record.unlink()
    assert store.validate()["problems"] == ["board_0001_r1: record missing"]
    with pytest.raises(ValueError, match="not valid"):
        export.export(store)


def test_same_pixels_with_two_labels_are_a_conflict(store):
    """A swapped FEN is legal, but it contradicts another board."""
    session = store.open_session()
    add(store, session, START)
    wrong = "rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w - - 0 1"
    image, box = screenshot(START["fen"], size=640)
    small = cv2.resize(image, (528, 528), interpolation=cv2.INTER_AREA)
    base, box = screenshot(START["fen"])
    base[: small.shape[0] // 60] = 90
    base[300, 300] += 1
    store.accept(base, box, wrong, "white", session, reviewer="t")
    found = store.validate()
    assert not found["valid"] and len(found["label_conflicts"]) >= 4


# Progress


def test_progress_and_missing_combinations(store, filled):
    empty = coverage.progress(store)
    assert empty["boards"] == 0 and len(empty["missing"]) == 26 + 4
    s = coverage.progress(filled)
    assert s["targets"]["opening"] == dict(done=5, real=5, drawn=0, target=5)
    assert s["final"]["done"] == 2 and s["sessions"] == 2 and len(s["sizes"]) == 2
    assert s["unique_squares"] < s["squares"] == 64 * s["boards"]
    assert "all classes: fewer than 2 sizes" not in s["missing"]
    assert "empty highlighted squares" not in s["missing"]
    assert s["coverage"]["white_king"]["positions_dark"] > 0
    assert coverage.next_planned(filled, "training")["id"] == "middlegame_04"
    after = coverage.next_planned(filled, "training", "endgame_05")
    assert after["id"] == "black_bottom_03"
    assert coverage.next_planned(filled, "final", "final_10")["id"] == "final_03"


# Splits and export


def test_sources_never_cross_splits(filled):
    rows = filled.boards()
    split = export.assign(rows, 0.2, 42)
    assert split == export.assign(rows, 0.2, 42)
    assert set(split.values()) == {"train", "validation", "test"}
    assert not any(export.isolation(rows, split).values())
    assert split["board_0001"] == "train"
    assert {split[r["id"]] for r in rows if r["purpose"] == "final"} == {"test"}
    # Variants of one position or one game form a single group.
    linked = [
        dict(id="a", position_id="1", game_id="x"),
        dict(id="b", position_id="2", game_id="y"),
        dict(id="c", position_id="2", game_id="x"),
        dict(id="d", position_id="3", game_id="z"),
    ]
    assert [[r["id"] for r in g] for g in export.groups(linked)] == [
        ["a", "b", "c"],
        ["d"],
    ]


def test_export_is_complete_and_immutable(filled, exported):
    folder = io.Path(exported["folder"])
    assert export.verify(folder)["signature"] == exported["signature"]
    assert exported["squares"]["test"] == 128
    assert exported["train_occurrences"] == 64 * exported["boards"]["train"]
    assert exported["squares"]["train"] < exported["train_occurrences"]
    assert exported["squares_also_in_train"]["validation"] > 0
    assert not exported["training_ready"] and exported["open_points"]
    train = [r for r in io.rows(folder / "manifests/train.jsonl")]
    assert len({r["fingerprint"] for r in train}) == len(train)
    pixels = np.stack([io.image(folder / r["path"])[:, :, ::-1] for r in train]) / 255
    assert np.allclose(pixels.mean((0, 1, 2)), exported["normalization"]["mean"])
    colors = exported["highlight_colors"]
    assert colors and all(v == [list(MARK[k][::-1])] for k, v in colors.items())
    again = export.export(filled, folder.parent)
    assert again["created_at"] == exported["created_at"]


def test_changed_export_is_refused(filled, tmp_path):
    result = export.export(filled, tmp_path)
    folder = io.Path(result["folder"])
    row = io.rows(folder / "manifests/train.jsonl")[0]
    io.save_image(folder / row["path"], np.zeros((64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="changed"):
        export.verify(folder)
    (folder / "complete.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        export.verify(folder)


def test_training_view(exported):
    folder = io.Path(exported["folder"])
    heavy = Augmentation(background_swap=0.5, highlight_swap=0.5)
    data = SpecialistData(folder, augmentation=heavy)
    x, class_id = data[0]
    assert x.shape == (3, 64, 64) and x.dtype == np.float32
    assert class_id == data.rows[0]["class_id"]
    # One fixed style leaves only a few dozen different squares.
    count = len(data)
    first = [data.view(i) for i in range(count)]
    again = [data.view(i) for i in range(count)]
    assert all(
        np.array_equal(a[0], b[0]) and a[2] == b[2]
        for a, b in zip(first, again, strict=True)
    )
    swaps = {steps.get("swap") for _, _, steps in first}
    data.set_epoch(1)
    swaps |= {data.view(i)[2].get("swap") for i in range(count)}
    assert {"highlight", "on light", "on dark"} <= swaps
    assert any(not np.array_equal(a[0], data.view(i)[0]) for i, a in enumerate(first))
    valid = SpecialistData(folder, "validation", augmentation=heavy)
    for i in range(20):
        image, _, steps = valid.view(i)
        assert steps == {} and np.array_equal(image, valid.original(i))
    with pytest.raises(ValueError, match="reserved"):
        SpecialistData(folder, "test")
    assert len(SpecialistData(folder, "test", final_evaluation=True)) == 128


# Baseline


def general(boards):
    """Stand-in for Model C: always certain that a square is empty."""
    p = np.zeros((*boards.shape[:2], 13))
    p[..., 0] = 1
    return p


def test_baseline(store, filled):
    model = (general, dict(experiment="C"))
    assert "nothing was measured" in baseline.compare(store, model=model)["status"]
    result = baseline.compare(filled, model=model)
    assert result["split"] == "validation" and result["status"] == "measured"
    found = result["methods"]["template_matching"]
    assert found["boards"] == len(result["boards"]) and found["square_accuracy"] > 0.8
    assert result["methods"]["general_model_c"]["occupied_accuracy"] == 0
    assert result["methods"]["general_model_c"]["empty_accuracy"] == 1
    assert baseline.compare(filled, final=True, model=model)["split"] == "test"
    rows = filled.boards()
    with pytest.raises(ValueError, match="training boards only"):
        baseline.templates(filled, rows)
    with pytest.raises(ValueError, match="No accepted"):
        baseline.templates(filled, [])


def test_template_matcher_uses_only_pixels(filled):
    row = filled.boards("training")[0]
    squares, truth = filled.squares(row), baseline.ids(row)
    matcher = baseline.templates(filled, [row])
    order = np.random.default_rng(3).permutation(64)
    assert np.array_equal(matcher.predict(squares[order]), truth[order])
    moved = np.roll(squares, 1, axis=2)
    assert (matcher.predict(moved) == truth).mean() == 1


def test_diagnostic_picture(tmp_path):
    with pytest.raises(ValueError, match="reference analysis"):
        baseline.diagnose(tmp_path)
    image, _ = screenshot(START["fen"], size=640)
    source = tmp_path / "reference.png"
    source.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    reference.run(tmp_path, source)
    result = baseline.diagnose(tmp_path, model=(general, {}))
    assert result["correct_empty"] == 32 and result["correct_occupied"] == 0
    assert len(result["errors"]) == 32 and not result["exact_board"]
    assert (tmp_path / "previews/model_c_reference.png").is_file()


# Settings and commands


def test_settings(tmp_path):
    assert load_settings(tmp_path / "none.yaml") == Settings()
    assert load_settings() == Settings()
    path = tmp_path / "s.yaml"
    for text in (
        "specialist: {targets: {start: 1}}",
        "specialist: {unknown: 1}",
        "specialist: {validation_share: 0.9}",
        "specialist: {final_target: -1}",
        "specialist: {theme_id: 'a b'}",
        "specialist: {augmentation: {background_swap: 2}}",
        "specialist: {augmentation: {background_swap: 0.6, highlight_swap: 0.6}}",
        "specialist: {augmentation: {probabilities: {rotation: 1}}}",
        "other: 1",
    ):
        path.write_text(text, encoding="utf8")
        with pytest.raises(ValueError):
            load_settings(path)


def test_commands(tmp_path, capsys):
    root = tmp_path / "root"
    image, _ = screenshot(START["fen"], size=640)
    source = tmp_path / "board.png"
    source.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    base = ["specialist", "--root", str(root)]
    assert main([*base, "reference", "--image", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["square_sizes"] == [[80, 80]]
    assert main([*base, "positions"]) == 0
    assert main([*base, "stats"]) == 0
    assert "Missing (30)" in capsys.readouterr().out
    assert main([*base, "stats", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["boards"] == 0
    assert main([*base, "baseline"]) == 0
    assert "nothing was measured" in capsys.readouterr().out
    assert main([*base, "validate"]) == 0
    assert main([*base, "validate", "--export"]) == 1
    store = Store(root)
    row = add(store, store.open_session(), START)
    capsys.readouterr()
    assert main([*base, "validate", "--export"]) == 0
    assert '"training_ready": false' in capsys.readouterr().out
    (root / row["board_path"]).unlink()
    assert main([*base, "validate"]) == 1
    assert main([*base, "reference", "--image", str(tmp_path / "no.png")]) == 1
    for topic in ("collect", "inspect", "baseline"):
        with pytest.raises(SystemExit) as stop:
            main(["specialist", topic, "--help"])
        assert stop.value.code == 0


# Drawn boards


def test_drawn_boards(store):
    session = store.open_session()
    with pytest.raises(ValueError, match="No accepted"):
        rendering.render(store)
    add(store, session, START)
    with pytest.raises(ValueError, match="both square colors: white_queen"):
        rendering.render(store)
    by_id = {r["id"]: r for r in PLAN}
    for name in ("opening_03", "middlegame_01", "endgame_01"):
        add(store, session, by_id[name])
    result = rendering.render(store)
    assert result["drawn_now"] == 22 and len(result["waiting_for_highlight_color"]) == 5
    assert max(c["mean_error"] for c in result["fidelity"]) < 0.5
    # A drawing equals an independent picture of the same position.
    for row in store.rendered()[::5]:
        image, (x, y, w, h) = screenshot(row["fen"], row["orientation"])
        gap = np.abs(image[y : y + h, x : x + w].astype(int) - store.crop(row))
        assert gap.mean() < 0.5
    assert rendering.render(store)["drawn_now"] == 0
    assert len(store.boards()) == 4 and store.validate()["valid"]
    s = coverage.progress(store)
    assert s["targets"]["middlegame"]["real"] == 1 and s["drawn"] == 22
    assert coverage.next_planned(store, "training")["id"] == "highlighted_01"

    # A real highlighted board supplies the color. Both tones are needed.
    for row in TRAIN[-5:]:
        add(store, session, row)
    assert rendering.Theme(store).marks
    result = export.export(store)
    rows = io.rows(io.Path(result["folder"]) / "manifests/boards.jsonl")
    drawn = [r for r in rows if r["status"] == "rendered"]
    assert result["drawn_boards"] == len(drawn) == 22
    assert {r["split"] for r in drawn} == {"train"}
    sources = {name for r in drawn for name in r["sources"]}
    real = [r for r in rows if r["status"] == "verified"]
    assert {r["split"] for r in real if f"{r['id']}_r1" in sources} == {"train"}
    assert "validation" in {r["split"] for r in real}
    assert result["drawn_squares"] <= result["squares"]["train"]

    # A real board replaces its drawing, and a changed drawing is found.
    add(store, session, by_id["opening_01"])
    assert len(store.rendered()) == 21
    path = store.root / store.rendered()[0]["board_path"]
    path.write_bytes(b"x")
    assert "drawn board changed" in store.validate()["problems"][0]


def test_drawings_never_share_a_position_with_measured_boards(store):
    session = store.open_session()
    by_id = {r["id"]: r for r in PLAN}
    for name in ("start_01", "opening_03", "middlegame_01", "endgame_01"):
        add(store, session, by_id[name])
    rendering.render(store)
    for name in ("opening_01", "opening_02", "opening_04", "opening_05"):
        add(store, session, by_id[name], size=640)
    rows, drawn, split = export.split_boards(store)
    measured = {r["position_id"] for r in rows if split[r["id"]] != "train"}
    assert measured and not measured & {r["position_id"] for r in drawn}
