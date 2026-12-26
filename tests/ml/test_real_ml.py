"""Phase 8.3 inference, report and inspector with untrained weights."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import real_fixture as fixture  # noqa: E402
from test_generalization import write_run  # noqa: E402

from chessvision import cli  # noqa: E402
from chessvision.dataset import manifest as io  # noqa: E402
from chessvision.evaluation import reporting as styles_reporting  # noqa: E402
from chessvision.evaluation.real import (  # noqa: E402
    analysis,
    annotation,
    inspector,
    pipeline,
    reporting,
)
from chessvision.ml.training import reporting as training_reporting  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    base = tmp_path_factory.mktemp("real_ml")
    root = fixture.dataset(base)
    annotation.validate(root)
    run = write_run(base / "experiments")
    output = base / "real"
    folder, new = pipeline.run(root, run, ("A", "C"), output, device="cpu", show=str)
    assert new
    return root, run, output, folder


def test_measurement_is_complete_and_repeatable(setup, tmp_path):
    root, run, output, folder = setup
    metrics = io.read(folder / "metrics.json")
    m = metrics["C"]
    assert m["reference"]["boards"]["boards"] == 3
    assert m["automatic"]["boards"]["boards"] == 2
    e = m["end_to_end"]
    assert (e["detected"], e["boards"]) == (2, 3) and e["max_errors"] == 64
    # Conditional accuracy on found boards scales to the end-to-end value.
    found = m["automatic"]["squares"]["accuracy"]
    assert e["accuracy"] == pytest.approx(found * 2 / 3)
    assert m["pieces"]["squares"]["samples"] == 17
    assert m["backgrounds"]["squares"] == 18
    assert m["backgrounds_all_files"]["squares"] == 27
    assert "pieces_cropped" not in m
    total = sum(v["all"] for v in m["attribution"].values())
    assert total == 3 * 64
    assert pipeline.run(root, run, ("A", "C"), output) == (folder, False)
    again, _ = pipeline.run(root, run, ("A", "C"), tmp_path, device="cpu", show=str)
    assert io.read(again / "metrics.json") == metrics


def test_truth_never_reaches_the_model(setup, tmp_path):
    """Other labels change the score but not a single output."""
    root, run, _, folder = setup
    other = fixture.dataset(tmp_path)
    records = annotation.load(other)
    turned = annotation.board_labels("8/8/8/8/8/8/8/K6k", "white")
    annotation.review(records, "boards_01", "test", labels=turned)
    annotation.save(other, records)
    annotation.validate(other)
    second, _ = pipeline.run(
        other, run, ("A", "C"), tmp_path / "out", device="cpu", show=str
    )
    for name in ("reference", "automatic"):
        with (
            np.load(folder / f"C_{name}.npz") as a,
            np.load(second / f"C_{name}.npz") as b,
        ):
            assert np.array_equal(a["logits"], b["logits"])


def test_results_reject_a_changed_reference(setup, tmp_path):
    folder = setup[3]
    with pytest.raises(ValueError, match="No completed"):
        analysis.RealResults(tmp_path)
    for path in folder.iterdir():
        if path.is_file():
            (tmp_path / path.name).write_bytes(path.read_bytes())
    protocol = io.read(tmp_path / "protocol.json")
    protocol["reference"]["signature"] = "0"
    io.write(tmp_path / "protocol.json", protocol)
    with pytest.raises(ValueError, match="reference changed"):
        analysis.RealResults(tmp_path)


def test_report_and_commands(setup, monkeypatch, capsys):
    root, run, output, folder = setup

    def small(figure, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=30)

    for module in (reporting, training_reporting, styles_reporting):
        monkeypatch.setattr(module, "_save", small)
    base = ["evaluate", "real", "--output", str(output), "--checkpoint", str(run)]
    assert cli.main([*base, "--benchmark", "--device", "cpu"]) == 0
    speed = io.read(folder / "performance.json")
    assert speed["missed_boards"] == ["boards_03"]
    assert speed["stages"]["total"]["median_ms"] > 0
    assert "No live capture" in speed["estimated_fps_note"]
    assert cli.main([*base, "--benchmark", "--model", "B"]) == 1
    text = reporting.report(folder, workers=1).read_text(encoding="utf8")
    assert "Kareler bağımsız gözlem değildir" in text and "bulunamadı" in text
    for name in ("synthetic_to_real", "boards", "previews", "latency", "detections"):
        assert (folder / f"plots/{name}.png").is_file()
    assert (folder / "board_views/C_boards_03.png").is_file()
    assert io.read(folder / "errors/counts.json").keys() == {"A", "C"}
    assert (folder / "tables/boards.csv").is_file()
    capsys.readouterr()
    assert cli.main([*base, "--compare"]) == 0
    assert "Dolu kare" in capsys.readouterr().out
    assert cli.main([*base, "--run"]) == 0
    assert "yinelenmedi" in capsys.readouterr().out
    single = str(run / "C_standard/best.pt")
    assert cli.main([*base[:-1], single, "--compare"]) == 1
    assert "No completed evaluation" in capsys.readouterr().err
    monkeypatch.setattr(inspector, "loop", lambda title, view: print(title))
    assert cli.main([*base, "--inspect"]) == 0
    assert "Real World Evaluation" in capsys.readouterr().out


def test_inspector_navigation(setup):
    view = inspector.Inspector(setup[3])
    assert view.model == "C" and view.name == "reference"
    assert view.draw().shape == (760, 1330, 3)
    for key in "gcpm1n2":
        assert view.key(key) and view.draw().any()
    view.key("m")
    view.key("b")
    assert view.name == "automatic"
    while view.row["id"] != "boards_03":
        view.key("n")
    assert view.found.one("C", "automatic", "boards_03") is None
    assert view.draw().any() and view.key("x")
    view.key("b")
    view.key("f")
    assert view.incorrect and view.draw().any()
    view.key("x")
    assert view.click(inspector.LEFT + 60, inspector.TOP + 5) and view.square == 1
    for expected in ("pieces", "backgrounds", "boards"):
        view.key("v")
        assert view.view == expected
        for key in "mcmn":
            view.key(key)
            assert view.draw().any()
    view.matches = []
    assert view.row is None and view.draw().any()
    assert view.key("z") and not view.key("q")
