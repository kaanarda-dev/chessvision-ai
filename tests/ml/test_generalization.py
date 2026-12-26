"""Verified checkpoints, complete evaluation, report and inspector."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chessvision import cli  # noqa: E402
from chessvision.dataset import manifest as io  # noqa: E402
from chessvision.evaluation import generation, inspector, reporting, runner  # noqa: E402
from chessvision.evaluation.analysis import Results  # noqa: E402
from chessvision.ml.core.checkpoints import save_checkpoint  # noqa: E402
from chessvision.ml.core.configuration import MLConfig  # noqa: E402
from chessvision.ml.generalization import (  # noqa: E402
    locate,
    predict,
    probabilities,
    verify,
)
from chessvision.ml.models.registry import build_model  # noqa: E402
from chessvision.ml.training import reporting as training_reporting  # noqa: E402
from chessvision.ml.training.experiment import (  # noqa: E402
    EXPERIMENTS,
    state_fingerprint,
    with_experiment,
)

CPU = torch.device("cpu")


def write_run(root, name="phase7_test", keys=("A", "C")):
    """Untrained weights in the exact layout of a finished training run."""
    run = root / name
    info = dict(
        run_id=name,
        created="2026-01-01T00:00:00",
        planned=list(keys),
        dataset=dict(version="v", fingerprint="f"),
        normalization=dict(mean=[0.5] * 3, std=[0.25] * 3),
    )
    for number, key in enumerate(keys):
        spec = EXPERIMENTS[key]
        config = with_experiment(MLConfig(), spec)
        config = replace(config, device=replace(config.device, tf32=False))
        model = build_model(config.model, seed=number)
        save_checkpoint(
            run / spec.folder / "best.pt",
            model,
            config,
            kind="trained",
            dataset=info["dataset"],
            normalization=info["normalization"],
            epoch=3,
            metrics=dict(val_macro_f1=0.1),
        )
        best = dict(epoch=3, model_fingerprint=state_fingerprint(model.state_dict()))
        io.write(run / spec.folder / "metrics.json", dict(best=best))
    io.write(run / "run.json", info)
    return run


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("generalization")
    output = root / "evaluations"
    dataset = generation.build(output, seed=11, count=8)
    run = write_run(root / "experiments")
    folder, new = runner.run(
        dataset, run, ("A", "C"), output, device="cpu", batch_size=200, show=str
    )
    assert new
    return output, dataset, run, folder


def test_checkpoint_verification(tmp_path):
    run = write_run(tmp_path)
    found = verify(run, "C", CPU)
    assert found.record["augmentation"] == "standard" and not found.model.training
    path = run / "C_standard/metrics.json"
    good = io.read(path)
    io.write(path, dict(best=dict(good["best"], model_fingerprint="0")))
    with pytest.raises(ValueError, match="not the selected model"):
        verify(run, "C", CPU)
    io.write(path, dict(best=dict(good["best"], epoch=9)))
    with pytest.raises(ValueError, match="epoch differs"):
        verify(run, "C", CPU)
    io.write(path, good)
    info = io.read(run / "run.json")
    io.write(
        run / "run.json", dict(info, normalization=dict(mean=[0] * 3, std=[1] * 3))
    )
    with pytest.raises(ValueError, match="normalization"):
        verify(run, "C", CPU)


def test_swapped_experiments_are_detected(tmp_path):
    run = write_run(tmp_path)
    a, c = run / "A_none", run / "C_standard"
    for name in ("best.pt", "metrics.json"):
        (c / name).write_bytes((a / name).read_bytes())
    with pytest.raises(ValueError, match="augmentation profile"):
        verify(run, "C", CPU)


def test_locate_accepts_name_folder_and_file(tmp_path):
    run = write_run(tmp_path)
    assert locate("phase7_test", tmp_path) == (run, ("A", "C"))
    assert locate(str(run), tmp_path / "other")[0] == run.resolve()
    assert locate(run / "C_standard/best.pt", tmp_path)[1] == ("C",)
    other = tmp_path / "best.pt"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match="inside a Phase 7 run"):
        locate(other, tmp_path)


def test_prediction_is_batch_independent_and_changes_nothing(setup):
    _, dataset, run, _ = setup
    images, labels, _ = generation.load(dataset, "D2")
    found = verify(run, "A", CPU)
    before = state_fingerprint(found.model.state_dict())
    a = predict(found, images[:1], CPU, 64)
    b = predict(found, images[:1], CPU, 7)
    assert a.shape == (1, 64, 13) and a.dtype == np.float32
    np.testing.assert_allclose(a, b, atol=1e-4)
    assert state_fingerprint(found.model.state_dict()) == before
    p, losses = probabilities(a, labels[:1])
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-12)
    expected = torch.nn.functional.cross_entropy(
        torch.from_numpy(a).double().view(-1, 13), torch.from_numpy(labels[:1]).view(-1)
    )
    assert losses.mean() == pytest.approx(float(expected))
    with pytest.raises(ValueError, match="Batch size"):
        predict(found, images[:1], CPU, 0)
    found.model.train()
    with pytest.raises(ValueError, match="evaluation mode"):
        predict(found, images[:1], CPU)


def test_every_combination_is_stored_with_its_protocol(setup):
    output, dataset, run, folder = setup
    metrics = io.read(folder / "metrics.json")
    assert set(metrics) == {f"{m}/{d}" for m in "AC" for d in generation.DOMAINS}
    protocol = io.read(folder / "protocol.json")
    assert protocol["dataset_signature"] == generation.open_frozen(dataset)["signature"]
    assert set(protocol["models"]) == {"A", "C"}
    with (folder / "predictions_C_D4.csv").open(encoding="utf8") as stream:
        assert sum(1 for _ in stream) == 8 * 64 + 1
    before = (folder / "metrics.json").stat().st_mtime_ns
    assert runner.run(dataset, run, ("A", "C"), output) == (folder, False)
    assert (folder / "metrics.json").stat().st_mtime_ns == before


def test_second_measurement_gives_the_same_metrics(setup, tmp_path):
    _, dataset, run, folder = setup
    again, _ = runner.run(
        dataset, run, ("A", "C"), tmp_path, device="cpu", batch_size=200, show=str
    )
    for name in ("metrics.json", "uncertainty.json"):
        assert io.read(again / name) == io.read(folder / name)


def test_results_must_be_complete_and_aligned(setup, tmp_path):
    folder = setup[3]
    with pytest.raises(ValueError, match="No completed"):
        Results(tmp_path)
    for path in folder.iterdir():
        if path.suffix in (".json", ".npz"):
            (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "A_D1.npz").write_bytes((folder / "A_D2.npz").read_bytes())
    with pytest.raises(ValueError, match="do not match"):
        Results(tmp_path)


def test_report_writes_tables_figures_and_galleries(setup, monkeypatch, capsys):
    output, dataset, run, folder = setup

    def small(figure, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=30)

    monkeypatch.setattr(reporting, "_save", small)
    monkeypatch.setattr(training_reporting, "_save", small)
    path = reporting.report(folder, workers=1)
    text = path.read_text(encoding="utf8")
    assert "gerçek ekran başarısı değildir" in text and "| D4 | C |" in text
    for name in ("summary", "intervals", "style_types", "style_level"):
        assert (folder / f"tables/{name}.csv").stat().st_size
    for name in ("occupied_accuracy", "reliability_D4", "style_class_recall_D2"):
        assert (folder / f"plots/{name}.png").is_file()
    assert (folder / "plots/confusion/C_D4/confusion_matrix.png").is_file()
    counts = io.read(folder / "errors/counts.json")
    found = Results(folder)
    y, z = found.labels["D4"], found.predicted("C", "D4")
    assert counts["C"]["D4/incorrect"] == (y != z).sum() > 0
    assert (folder / "errors/C_D4_incorrect.png").is_file()
    assert list((folder / "board_views").glob("D4_C_worst.png"))
    base = ["evaluate", "styles", "--output", str(output), "--checkpoint", str(run)]
    assert cli.main([*base, "--compare"]) == 0
    assert "Dolu kare" in capsys.readouterr().out


def test_cli_run_and_single_checkpoint(setup, capsys):
    output, _, run, folder = setup
    base = ["evaluate", "styles", "--output", str(output), "--run", "--device", "cpu"]
    assert cli.main([*base, "--checkpoint", str(run)]) == 0
    out = capsys.readouterr().out
    assert "yinelenmedi" in out and str(folder) in out
    assert cli.main([*base, "--checkpoint", "unknown"]) == 1
    assert "Unknown run" in capsys.readouterr().err
    assert cli.main([*base, "--checkpoint", str(run / "C_standard/best.pt")]) == 0
    assert folder.with_name(folder.name + "_C").is_dir()


def test_inspector_navigation(setup):
    view = inspector.Inspector(setup[3])
    assert view.draw().shape == (728, 1330, 3) and view.model == "C"
    pair = view.pair
    assert view.key("d") and view.domain == "D1" and view.pair == pair
    for key in "1fffdstcexna2":
        assert view.key(key)
        assert view.draw().dtype == np.uint8
    assert view.key("r") and view.filter == 0 and len(view.matches) == 8
    assert view.click(inspector.MIDDLE + 60, inspector.TOP + 5) and view.square == 1
    assert not view.click(1, 1)
    view.matches = []
    assert view.pair is None and view.draw().any()
    assert view.key("z") and not view.key("q")


def test_inspector_window_loop(setup, monkeypatch):
    shown, keys = [], iter([ord("n"), -1, ord("q")])
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(
        cv2,
        "setMouseCallback",
        lambda name, f: f(cv2.EVENT_LBUTTONDOWN, 30, 200, 0, None),
    )
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.append(image))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    output, _, run, _ = setup
    base = ["evaluate", "styles", "--output", str(output), "--checkpoint", str(run)]
    assert cli.main([*base, "--inspect"]) == 0
    assert len(shown) == 2
