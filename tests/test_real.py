"""Phase 8.3 import, annotation, geometry and metrics without PyTorch."""

import zipfile

import cv2
import numpy as np
import pytest
import real_fixture as fixture

from chessvision import cli
from chessvision.dataset import manifest as io
from chessvision.evaluation.real import annotation, editor, importer, pipeline
from chessvision.evaluation.real.window import loop


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    return fixture.dataset(tmp_path_factory.mktemp("real"))


@pytest.fixture
def root(tmp_path):
    return fixture.dataset(tmp_path)


# Import


def test_import_keeps_unicode_names_order_and_archives(tmp_path):
    folder = tmp_path / "arşiv"
    fixture.archives(folder)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    root, missing = importer.import_archives(folder, tmp_path / "çıktı")
    rows = io.rows(root / "images.jsonl")
    assert not missing and len(rows) == 8
    boards = [r for r in rows if r["kind"] == "boards"]
    assert [r["filename"] for r in boards] == [
        "Görüntü_1.png",
        "Görüntü_2.png",
        "Görüntü_10.png",
    ]
    assert importer.read_image(root / boards[0]["path"]).shape == (652, 652, 3)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert importer.import_archives(folder, tmp_path / "çıktı") == (root, [])
    assert importer.latest(tmp_path / "çıktı") == root
    assert importer.latest(tmp_path / "çıktı", root.name) == root.resolve()


def test_missing_archives_are_reported_not_invented(tmp_path):
    with pytest.raises(ValueError, match="No archive found"):
        importer.import_archives(tmp_path, tmp_path / "out")
    fixture.archive(tmp_path / "taşlar.zip", {"a.png": fixture.preview()})
    root, missing = importer.import_archives(tmp_path, tmp_path / "out")
    assert len(missing) == 2 and io.read(root / "import.json")["images"] == 1
    with pytest.raises(ValueError, match="Unknown real dataset"):
        importer.latest(tmp_path / "out", "other")
    with pytest.raises(ValueError, match="No imported"):
        importer.latest(tmp_path / "empty")


@pytest.mark.parametrize(
    "name", ["../a.png", "/a.png", "C:/a.png", "a/../../b.png", "con.png", "a./b.png"]
)
def test_unsafe_paths_write_nothing(tmp_path, name):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as target:
        target.writestr("good.png", fixture.png(fixture.preview()))
        target.writestr(name, b"x")
    with pytest.raises(ValueError, match="Unsafe"):
        importer.extract(tmp_path / "x.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_other_files_duplicates_and_damaged_images_are_rejected(tmp_path):
    path = tmp_path / "x.zip"
    fixture.archive(path, {"a.png": fixture.preview(), "A.png": fixture.preview()})
    with pytest.raises(ValueError, match="Duplicate"):
        importer.extract(path, tmp_path / "out")
    with zipfile.ZipFile(path, "w") as target:
        target.writestr("run.exe", b"x")
    with pytest.raises(ValueError, match="only PNG"):
        importer.extract(path, tmp_path / "out")
    with zipfile.ZipFile(path, "w") as target:
        target.writestr("a.png", b"not an image")
    with pytest.raises(ValueError, match="Unreadable"):
        importer.extract(path, tmp_path / "out")


def test_names_without_the_utf8_flag():
    info = zipfile.ZipInfo("taş.png".encode("cp857").decode("cp437"))
    assert importer.member_name(info) == "taş.png"
    info = zipfile.ZipInfo("taş.png".encode().decode("cp437"))
    assert importer.member_name(info) == "taş.png"


# Reference geometry and labels


def test_starting_position_labels_for_both_orientations():
    white = annotation.board_labels(annotation.START, "white")
    assert white[0] == "black_rook" and white[4] == "black_king"
    assert white[8:16] == ["black_pawn"] * 8 and set(white[16:48]) == {"empty"}
    assert white[59] == "white_queen" and white[60] == "white_king"
    black = annotation.board_labels(annotation.START, "black")
    assert black == white[::-1] and black[3] == "white_king"


def test_box_estimate_finds_grid_and_cropped_edge():
    image = fixture.board("walnut", size=744)
    box, _ = annotation.estimate_box(image, 8)
    assert max(abs(a - b) for a, b in zip(box, (0, 0, 744, 744), strict=True)) <= 1
    cut = image[:, 4:]
    box, _ = annotation.estimate_box(cut, 8, pitch=93.0)
    assert box[0] == -4 and annotation.overhang(box, 740, 744) == [4, 0, 0, 0]
    assert annotation.visible(box, 740, 744) == [0, 0, 740, 744]
    padded, shifted = annotation.complete(cut, box)
    assert padded.shape == image.shape and shifted == (0, 0, 744, 744)
    assert (padded[:, :4] == cut[:, :1]).all()
    assert np.array_equal(padded[:, 4:], cut)


def test_extraction_of_boards_and_previews(ready):
    records = annotation.load(ready)
    squares = annotation.reference_squares(ready, records[0])
    assert squares.shape == (64, 64, 64, 3) and squares.dtype == np.uint8
    # At 64 pixels per square no resizing happens, so pixels must be equal.
    source = cv2.cvtColor(fixture.board(), cv2.COLOR_BGR2RGB)
    assert np.array_equal(squares[9], source[64:128, 64:128])
    row = next(r for r in records if r["id"] == "pieces_01")
    small = annotation.reference_squares(ready, row)
    source = cv2.cvtColor(fixture.preview(), cv2.COLOR_BGR2RGB)
    assert small.shape == (9, 64, 64, 3)
    assert np.array_equal(small[5], source[64:128, 128:192])


def test_pending_annotations_cannot_be_frozen(tmp_path):
    fixture.archives(tmp_path / "a")
    root, _ = importer.import_archives(tmp_path / "a", tmp_path / "real")
    with pytest.raises(ValueError, match="No annotations"):
        annotation.load(root)
    annotation.propose(root)
    with pytest.raises(ValueError, match="Pending annotations"):
        annotation.validate(root)
    with pytest.raises(ValueError, match="Freeze the annotations"):
        annotation.open_reference(root)


def test_freeze_detects_later_changes(root):
    info = annotation.validate(root)
    assert info["accepted"] == 8 and info["ambiguous_squares"] == 1
    assert annotation.validate(root) == info
    records = annotation.load(root)
    with pytest.raises(ValueError, match="frozen"):
        annotation.save(root, records)
    records[0]["labels"][0] = "empty"
    io.write(annotation.path_of(root), records)
    with pytest.raises(ValueError, match="changed after it was frozen"):
        annotation.open_reference(root)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(box=[-90, 0, 512, 512]), "outside"),
        (dict(box=[70, 70, 512, 300]), "square"),
        (dict(labels=["empty"] * 9), "number of labels"),
        (dict(labels=["dragon"] * 64), "unknown label"),
        (dict(labels=["empty"] * 64), "one king"),
        (dict(labels=["ambiguous"] * 64), "64 certain"),
        (dict(orientation="left"), "orientation"),
        (dict(category="other"), "category"),
        (dict(status="excluded", note=""), "needs a reason"),
        (dict(theme_id=""), "theme missing"),
        (dict(reviewer=""), "not reviewed"),
    ],
)
def test_invalid_annotations(ready, change, message):
    row = dict(annotation.load(ready)[0], **change)
    with pytest.raises(ValueError, match=message):
        annotation.check(row)


def test_review_rejects_unknown_fields_and_contact_sheet(ready):
    records = annotation.load(ready)
    with pytest.raises(ValueError, match="Unknown annotation"):
        annotation.review(records, "boards_99", "x")
    with pytest.raises(ValueError, match="Unknown annotation"):
        annotation.review(records, "boards_01", "x", sha256="0")
    image = fixture.board()
    before = image.copy()
    assert not np.array_equal(annotation.overlay(image, [0, 0, 512, 512], 8), image)
    assert np.array_equal(image, before)
    assert annotation.contact_sheet(ready, "boards", 120).is_file()


# Editor


def test_editor_changes_need_a_new_acceptance(root):
    view = editor.Editor(root, "me")
    assert view.draw().shape == (760, 1180, 3)
    x, y, w, h = view.row["box"]
    assert view.key("1") and view.key("l") and view.key("K")
    assert view.row["box"] == [x + 1, y + 5, w - 1, h - 5]
    assert view.row["status"] == "pending" and view.row["reviewer"] == "me"
    view.key("3"), view.key("j"), view.key("i")
    assert view.row["box"] == [x + 1, y + 5, w - 2, h - 6]
    view.opened()
    view.key("v")
    assert "four corners" in view.message
    for key in "1234v":
        view.key(key)
    assert view.message == "Accepted"
    assert annotation.load(root)[0]["box"] == [x + 1, y + 5, w - 2, h - 6]


def test_editor_labels_and_navigation(root):
    view = editor.Editor(root, "me")
    assert view.click(editor.LEFT + 300, editor.TOP + 300) and not view.click(1, 1)
    view.key("\t")
    view.square = 0
    for key in "n?.":
        view.key(key)
    assert view.row["labels"][:3] == ["black_knight", "ambiguous", "empty"]
    assert view.draw().any()
    view.key("\t")
    view.key("s")
    assert view.row["labels"] == annotation.board_labels(annotation.START, "white")
    view.key("o")
    assert view.row["orientation"] == "black"
    assert view.row["labels"][3] == "white_king"
    view.key("n")
    assert view.index == 1
    view.key("a")
    view.key("c")
    view.key("x")
    assert view.row["status"] == "excluded" and view.row["note"]
    assert not view.key("q")
    assert annotation.load(root)[0]["status"] == "excluded"


def test_editor_cannot_change_a_frozen_reference(root):
    annotation.validate(root)
    before = annotation.path_of(root).read_bytes()
    view = editor.Editor(root, "me")
    for key in "1lvxsc":
        view.key(key)
    assert not view.key("q") and "read only" in view.message
    assert annotation.path_of(root).read_bytes() == before


def test_window_loop(monkeypatch):
    class Viewer:
        keys, clicks = [], 0

        def draw(self):
            return np.zeros((2, 2, 3), np.uint8)

        def key(self, key):
            self.keys.append(key)
            return key != "q"

        def click(self, x, y):
            self.clicks += 1
            return True

    codes = iter([ord("N"), -1, ord("q")])
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(
        cv2, "setMouseCallback", lambda _, f: f(cv2.EVENT_LBUTTONDOWN, 1, 1, 0, None)
    )
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(codes))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    viewer = Viewer()
    loop("test", viewer)
    assert viewer.keys == ["n", "q"] and viewer.clicks == 1


# Detection, control boards and metrics


def test_detection_success_and_failure(ready):
    records = annotation.load(ready)
    images = [importer.read_image(ready / r["path"]) for r in records[:3]]
    found = pipeline.detect(images[0], records[0])
    assert found["detected"] and found["box_iou"] > 0.98
    assert found["max_corner_error"] < 4 and found["min_square_iou"] > 0.9
    missed = pipeline.detect(images[2], records[2])
    assert not missed["detected"] and missed["box"] is None
    assert missed["reason"] and "box_iou" not in missed


def test_geometry_of_a_shifted_box():
    row = dict(box=[0, 0, 80, 80], width=80, height=80, cells=8)
    perfect = pipeline.geometry([0, 0, 80, 80], row)
    assert perfect["box_iou"] == perfect["min_square_iou"] == 1
    moved = pipeline.geometry([3, 4, 80, 80], row)
    assert moved["max_corner_error"] == 5 and moved["mean_corner_error"] == 5
    assert moved["mean_square_iou"] == pytest.approx(42 / 158)


def test_control_boards_change_only_the_pieces(ready):
    records = annotation.load(ready)[:2]
    images, rows = pipeline.control_boards(ready, records)
    assert len(images) == len(rows) == 10
    assert {r["style_id"] for r in rows} == set(pipeline.STYLES)
    own = annotation.reference_squares(ready, records[0])
    # The fourth and fifth rank keep the original empty squares.
    assert np.array_equal(images[0][24:40], own[24:40])
    assert not np.array_equal(images[0][0], own[16])


def test_background_facts_find_the_duplicate(ready):
    rows = [r for r in annotation.load(ready) if r["kind"] == "backgrounds"]
    facts = pipeline.background_facts(ready, rows)
    assert facts["backgrounds_02"]["duplicate_of"] == "backgrounds_01"
    assert facts["backgrounds_02"]["same_file_as"] == "backgrounds_01"
    assert facts["backgrounds_01"]["duplicate_of"] is None
    assert facts["backgrounds_03"]["duplicate_of"] is None
    assert facts["backgrounds_01"]["brightness"] == "bright"


def one_hot(ids, value=1.0):
    p = np.full((*np.shape(ids), 13), (1 - value) / 12)
    np.put_along_axis(p, np.asarray(ids)[..., None], value, -1)
    return p


def test_failed_detections_count_as_wrong_end_to_end():
    labels = np.zeros((4, 64), int)
    labels[:, :32] = 1
    predicted = labels[:3].copy()
    predicted[0, 0] = 2
    result = pipeline.end_to_end(labels, predicted, [True, True, True, False])
    assert result["detection_rate"] == 0.75 and result["exact"] == 2
    assert result["occupied_accuracy"] == pytest.approx(95 / 128)
    assert result["empty_accuracy"] == 0.75 and result["max_errors"] == 64
    nothing = pipeline.end_to_end(labels, np.zeros((0, 64), int), [False] * 4)
    assert nothing["accuracy"] == 0 and nothing["exact"] == 0


def test_errors_are_assigned_to_one_stage():
    labels = np.zeros((2, 64), int)
    labels[:, :8] = 1
    reference, automatic = labels.copy(), labels[:1].copy()
    reference[0, 0] = automatic[0, 0] = 5
    automatic[0, 1] = 5
    reference[0, 2] = 5
    result = pipeline.attribution(labels, reference, automatic, [True, False])
    assert result["classifier"] == dict(all=1, occupied=1)
    assert result["localization"] == dict(all=1, occupied=1)
    assert result["only_automatic_correct"] == dict(all=1, occupied=1)
    assert result["both_correct"] == dict(all=61, occupied=5)
    assert result["missed_boards"] == dict(all=64, occupied=8)


def test_ambiguous_squares_and_missing_classes():
    labels = np.array([[9, 11, -1, 0, 0, 0, 2, 6, 4]])
    p = one_hot([[9, 11, 5, 0, 0, 0, 2, 5, 4]], 0.95)
    result = pipeline.flat_metrics(labels, p, np.zeros((1, 9)))
    assert result["excluded_squares"] == 1 and result["squares"]["samples"] == 8
    assert result["squares"]["occupied_accuracy"] == 0.8
    assert "white_pawn" in result["missing_classes"]
    assert "white_king" not in result["missing_classes"]
    # The macro average ignores classes that never occur.
    present = [c for c in result["squares"]["classes"] if c["support"]]
    expected = np.mean([c["f1"] for c in present])
    assert result["squares"]["macro_f1"] == pytest.approx(expected)
    high = {
        h["threshold"]: h["errors"] for h in result["confidence"]["high_confidence"]
    }
    assert high == {0.8: 1, 0.9: 1, 0.95: 1, 0.99: 0}


def test_false_occupancy_without_duplicates():
    p = one_hot([[0] * 9, [0] * 8 + [2]], 0.92)
    result = pipeline.background_metrics(p, np.array([True, True]))
    assert result["false_occupancy_rate"] == pytest.approx(1 / 18)
    assert result["false_pieces"] == {"white_knight": 1}
    assert result["false_above_90"] == 1
    clean = pipeline.background_metrics(p, np.array([True, False]))
    assert clean["empty_recall"] == 1 and clean["false_mean_confidence"] is None


# Commands


def test_cli_import_validate_and_errors(tmp_path, capsys, monkeypatch):
    fixture.archives(tmp_path / "a")
    base = ["evaluate", "real", "--output", str(tmp_path / "real")]
    assert cli.main([*base, "--validate"]) == 1
    assert "Use --import first" in capsys.readouterr().err
    (tmp_path / "a/taşlar.zip").rename(tmp_path / "a/other.zip")
    assert cli.main([*base, "--import", "--archives", str(tmp_path / "a")]) == 0
    assert "Missing archive" in capsys.readouterr().err
    assert cli.main([*base, "--validate"]) == 1
    assert "Pending" in capsys.readouterr().err
    root = importer.latest(tmp_path / "real")
    fixture.reviewed(root)
    opened = []
    monkeypatch.setattr(editor, "edit", lambda *a: opened.append(a))
    assert cli.main([*base, "--annotate", "--reviewer", "kaan"]) == 0
    assert opened == [(root.resolve(), "kaan")] or opened == [(root, "kaan")]
    assert cli.main([*base, "--validate"]) == 0
    assert (root / "frozen.json").is_file()


def test_edit_opens_the_window(root, monkeypatch):
    from chessvision.evaluation.real import window

    seen = []
    monkeypatch.setattr(window, "loop", lambda t, v, lower: seen.append((t, lower)))
    editor.edit(root, "me")
    assert seen == [(editor.WINDOW, False)]


def test_previous_evaluation_command_still_parses():
    from chessvision.evaluation.cli import parser

    args = parser().parse_args(["styles", "--run", "--seed", "3"])
    assert args.topic == "styles" and args.run and args.seed == 3
    with pytest.raises(SystemExit):
        parser().parse_args(["real", "--run", "--report"])
