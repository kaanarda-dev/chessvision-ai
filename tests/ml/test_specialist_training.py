"""Phase 8.4.2 on project-drawn boards: protocol, training, selection, campaign."""

import json
import shutil
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from specialist_fixture import add  # noqa: E402
from test_generalization import write_run  # noqa: E402

from chessvision.dataset import manifest as io  # noqa: E402
from chessvision.ml.core.checkpoints import load_checkpoint  # noqa: E402
from chessvision.ml.specialist import (  # noqa: E402
    benchmark,
    campaign,
    protocol,
    reporting,
    selection,
    training,
)
from chessvision.ml.training.experiment import state_fingerprint  # noqa: E402
from chessvision.specialist import cli, export, viewer  # noqa: E402
from chessvision.specialist.positions import plan  # noqa: E402
from chessvision.specialist.settings import Settings  # noqa: E402
from chessvision.specialist.store import Store  # noqa: E402

PLAN = protocol.Plan(epochs=2, seeds=(1, 2), piece_draws=2, empty_draws=4)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Eight training boards, two reserved boards and an untrained Model C."""
    root = tmp_path_factory.mktemp("specialist842")
    store = Store(root / "specialist", Settings(final_target=2))
    everything = plan()
    session = store.open_session()
    for row in [r for r in everything if r["purpose"] == "training"][:8]:
        add(store, session, row)
    session = store.open_session("final")
    for row in [r for r in everything if r["purpose"] == "final"][:2]:
        add(store, session, row, size=448)
    folder = export.export(store)["folder"]
    # The small collection misses targets on purpose. Only this flag is changed.
    path = Path(folder)
    info = io.read(path / "complete.json")
    io.write(path / "complete.json", info | dict(training_ready=True))
    phase7 = write_run(root / "experiments", keys=("C",))
    return store, path, phase7


@pytest.fixture(scope="module")
def trained(world):
    store, path, phase7 = world
    before = {p: p.read_bytes() for p in phase7.rglob("*") if p.is_file()}
    run = protocol.create(
        store.root / "experiments",
        path,
        PLAN,
        store.settings,
        training.describe_general(phase7),
        device="cpu",
    )
    results = training.run_all(run)
    assert before == {p: p.read_bytes() for p in phase7.rglob("*") if p.is_file()}
    return run, results


def test_plan_and_protocol_are_checked(world, tmp_path):
    store, path, phase7 = world
    with pytest.raises(ValueError, match="different integers"):
        protocol.Plan(seeds=(1, 1))
    with pytest.raises(ValueError, match="positive integer"):
        protocol.Plan(piece_draws=0)
    general = training.describe_general(phase7)
    run = protocol.create(tmp_path, path, PLAN, store.settings, general, device="cpu")
    frozen = protocol.load(run)
    assert protocol.plan_of(frozen) == PLAN and protocol.find(tmp_path) == run
    assert frozen["final_partition"]["squares"] == 128
    rates = [PLAN.config(s, 1).training.learning_rate for s in protocol.STRATEGIES]
    assert rates == [1e-3, 1e-4]
    io.write(run / "protocol.json", frozen | dict(plan=dict(frozen["plan"], epochs=9)))
    with pytest.raises(ValueError, match="was changed"):
        protocol.load(run)
    with pytest.raises(ValueError, match="Unknown specialist experiment"):
        protocol.find(tmp_path, "missing")
    info = io.read(path / "complete.json")
    try:
        io.write(path / "complete.json", info | dict(training_ready=False))
        with pytest.raises(ValueError, match="not ready"):
            protocol.create(tmp_path, path, PLAN, store.settings, general)
    finally:
        io.write(path / "complete.json", info)


def test_plan_file(tmp_path):
    assert protocol.load_plan() == protocol.Plan()  # Repository file.
    path = tmp_path / "s.yaml"
    assert protocol.load_plan(path) == protocol.Plan()
    path.write_text("experiment: {epochs: 3}")
    assert protocol.load_plan(path).epochs == 3
    path.write_text("experiment: {speed: 3}")
    with pytest.raises(ValueError, match="Invalid experiment settings"):
        protocol.load_plan(path)


def test_strategies_start_and_see_the_same_data(world, trained):
    run, results = trained
    frozen = protocol.load(run)
    by_name = {r["name"]: r for r in results}
    general = frozen["strategies"]["fine_tune"]["source"]["model_fingerprint"]
    assert by_name["fine_tune_seed1"]["initial_fingerprint"] == general
    assert by_name["fine_tune_seed2"]["initial_fingerprint"] == general
    scratch = {by_name[f"scratch_seed{s}"]["initial_fingerprint"] for s in (1, 2)}
    assert len(scratch) == 2 and general not in scratch
    histories = {n: io.read(run / "runs" / n / "history.json") for n in by_name}
    for seed in (1, 2):
        a, b = (histories[f"{s}_seed{seed}"] for s in protocol.STRATEGIES)
        assert [r["order_sha256"] for r in a] == [r["order_sha256"] for r in b]
        assert [r["rejections"] for r in a] == [r["rejections"] for r in b]
    one, two = histories["scratch_seed1"], histories["scratch_seed2"]
    assert one[0]["order_sha256"] != two[0]["order_sha256"]
    assert one[0]["train_samples"] == PLAN.draws == 28
    normal = {}
    for strategy in protocol.STRATEGIES:
        folder = run / "runs" / f"{strategy}_seed1"
        saved = load_checkpoint(folder / "best.pt", kind="trained")
        normal[strategy] = saved.data["normalization"]
        assert saved.data["dataset"] == frozen["dataset"]
        last = load_checkpoint(folder / "last.pt").data
        assert last["optimizer"] and last["epoch"] == 2
        groups = last["optimizer"]["param_groups"]
        assert [g["weight_decay"] for g in groups] == [1e-4, 0.0]
    assert normal["fine_tune"]["mean"] == [0.5] * 3 != normal["scratch"]["mean"]


def test_validation_is_never_augmented(trained):
    run, _ = trained
    train, validation = training.open_parts(protocol.load(run), 1)
    assert train.augmentation is not None and validation.augmentation is None
    view = training.Squares(
        validation, protocol.load(run)["strategies"]["scratch"]["normalization"]
    )
    for epoch in (0, 5):
        validation.set_epoch(epoch)
        x, y, trace = view[3]
        expected = view.normalizer.apply(validation.original(3))
        assert np.array_equal(x.numpy(), expected) and trace.tolist() == [3, 3, 0, 0]


def test_interrupted_run_continues_exactly(world, trained, tmp_path, monkeypatch):
    store, path, phase7 = world
    general = training.describe_general(phase7)
    run = protocol.create(tmp_path, path, PLAN, store.settings, general, device="cpu")
    real, calls = training._epoch, []

    def stop(*args):
        calls.append(args)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(training, "_epoch", stop)
    with pytest.raises(KeyboardInterrupt):
        training.run_one(run, "fine_tune", 1)
    folder = run / "runs/fine_tune_seed1"
    assert io.read(folder / "status.json")["state"] == "interrupted"
    monkeypatch.setattr(training, "_epoch", real)
    again = training.run_one(run, "fine_tune", 1)
    whole = io.read(trained[0] / "runs/fine_tune_seed1/metrics.json")
    assert again["last"]["model_fingerprint"] == whole["last"]["model_fingerprint"]
    assert again["best"]["model_fingerprint"] == whole["best"]["model_fingerprint"]
    assert training.run_one(run, "fine_tune", 1) == again
    with pytest.raises(ValueError, match="not part of the frozen protocol"):
        training.run_one(run, "scratch", 77)
    with pytest.raises(ValueError, match="Finish scratch_seed1"):
        selection.freeze(run)
    # A failure is recorded and does not look like a finished run.
    monkeypatch.setattr(training, "_epoch", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        training.run_one(run, "scratch", 1)
    assert io.read(run / "runs/scratch_seed1/status.json")["state"] == "failed"


def test_changed_pretrained_file_is_refused(world, tmp_path):
    store, path, _ = world
    phase7 = write_run(tmp_path / "phase7", keys=("C",))
    general = training.describe_general(phase7)
    run = protocol.create(tmp_path, path, PLAN, store.settings, general, device="cpu")
    file = phase7 / "C_standard/best.pt"
    file.write_bytes(file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checkpoint file changed"):
        training.run_one(run, "fine_tune", 1)


def fake(name, seed, f1, loss):
    scores = dict(macro_f1=f1, accuracy=f1)
    best = dict(validation=scores, validation_loss=loss)
    return dict(name=name, seed=seed, best=best)


def test_selection_rule():
    found = selection.choose(
        dict(
            scratch=[fake("s1", 1, 1.0, 0.3), fake("s2", 2, 1.0, 0.1)],
            fine_tune=[fake("f1", 1, 0.9, 0.0), fake("f2", 2, 1.0, 0.2)],
        )
    )
    assert found["primary_strategy"] == "scratch"
    assert found["strategies"]["scratch"]["representative"] == "s2"
    assert found["strategies"]["fine_tune"]["representative"] == "f2"
    same = [fake("a", 5, 1.0, 0.1), fake("b", 3, 1.0, 0.1)]
    found = selection.choose(dict(scratch=same, fine_tune=same))
    assert found["primary_strategy"] == "fine_tune"
    assert found["strategies"]["scratch"]["representative"] == "b"


def test_campaign_runs_once(world, trained, monkeypatch, capsys):
    store, path, phase7 = world
    run, _ = trained
    opened = []
    real = campaign.reserved_boards
    monkeypatch.setattr(
        campaign, "reserved_boards", lambda p: opened.append(1) or real(p)
    )
    with pytest.raises(ValueError, match="not frozen"):
        campaign.measure(run, store.root, device="cpu")
    chosen = selection.freeze(run)
    assert selection.freeze(run) == chosen and not opened
    with pytest.raises(ValueError, match="has not run yet"):
        campaign.cached(run)
    # A broken checkpoint is found before the reserved boards are opened.
    file = run / "runs/scratch_seed2/best.pt"
    good = file.read_bytes()
    file.write_bytes(good + b"x")
    with pytest.raises(ValueError, match="checkpoint file changed"):
        campaign.measure(run, store.root, device="cpu")
    file.write_bytes(good)
    ledger = run.parent / protocol.LEDGER
    assert not opened and not ledger.exists()
    base = ["--root", str(store.root)]
    assert cli.main([*base, "evaluate", "--final", "--device", "cpu"]) == 0
    assert "Measured now" in capsys.readouterr().out and opened == [1]
    result = campaign.cached(run)
    assert cli.main([*base, "evaluate", "--final", "--device", "cpu"]) == 0
    assert "Stored result" in capsys.readouterr().out and opened == [1]
    assert list(result["methods"]) == protocol.load(run)["final_methods"]
    assert result["squares"] == 128 and result["primary"] == chosen["primary"]
    for name, m in result["methods"].items():
        assert ("confidence" in m) == (not name.startswith("template"))
        assert m["boards"]["boards"] == 2 == len(m["per_board"])
        assert m["squares"]["errors"] == len(m["errors"])
        assert m["false_occupied"] + m["squares"]["occupied_errors"] == len(m["errors"])
    general = protocol.create(
        run.parent.parent / "other",
        path,
        PLAN,
        store.settings,
        training.describe_general(phase7),
    )
    assert general.is_dir()
    with pytest.raises(ValueError, match="already measured"):
        protocol.create(run.parent, path, PLAN, store.settings, {})
    # The older baseline command respects the same single access.
    assert cli.main([*base, "baseline", "--final"]) == 1
    entry = io.read(ledger)
    changed = {k: v | dict(selection="x") for k, v in entry.items()}
    io.write(ledger, changed)
    with pytest.raises(ValueError, match="already opened"):
        campaign._claim(run, protocol.load(run), chosen)
    io.write(ledger, entry)
    predictions = run / "final/predictions.npz"
    good = predictions.read_bytes()
    predictions.write_bytes(good + b"x")
    with pytest.raises(ValueError, match="predictions were changed"):
        campaign.cached(run)
    predictions.write_bytes(good)
    io.write(run / "selection.json", chosen | dict(primary="scratch_seed1", x=1))
    with pytest.raises(ValueError, match="selection was changed"):
        selection.read(run)
    io.write(run / "selection.json", chosen)


def test_error_details_and_missed_boards():
    rows = [
        dict(id=n, category="c", orientation="white") for n in ("board_a", "board_b")
    ]
    labels = np.zeros((2, 64), int)
    labels[0, :3] = 6, 12, 1
    found = labels.copy()
    found[0, 0], found[0, 2], found[1, 63] = 5, 0, 6
    d = campaign.details(labels, found, rows)
    assert (d["king_errors"], d["kings"], d["false_kings"]) == (1, 2, 1)
    assert (d["false_occupied"], d["missed_occupied"]) == (1, 1)
    assert d["errors"][0] == dict(
        board="board_a", square="a8", truth="white_king", predicted="white_queen"
    )
    a = campaign._automatic(labels, labels, np.array([True, False]), rows)
    assert a["detected"] == a["exact"] == 1 and a["square_accuracy"] == 0.5
    assert a["errors"][0]["predicted"] == "no board"


def test_benchmark_uses_no_reserved_board(world, trained, monkeypatch):
    store, _, _ = world
    run, _ = trained
    selection.freeze(run)
    monkeypatch.setattr(campaign, "reserved_boards", lambda p: 1 / 0)
    monkeypatch.setattr(
        benchmark, "select_device", lambda _: Namespace(device=torch.device("cpu"))
    )
    result = benchmark.measure(run, store.root, repeats=1)
    assert result["boards"] == 8 and "model_c cpu" in result["methods"]
    for m in result["methods"].values():
        assert m["board"]["median_ms"] > 0 and m["end_to_end"]["samples"] > 0
    with pytest.raises(ValueError, match="positive integer"):
        benchmark.measure(run, store.root, repeats=0)


def test_command_line_training(world, trained, tmp_path, monkeypatch, capsys):
    store, path, phase7 = world
    config = tmp_path / "s.yaml"
    config.write_text(
        "specialist: {}\n"
        "experiment: {epochs: 1, seeds: [4], piece_draws: 1, empty_draws: 2}\n"
    )
    other = tmp_path / "specialist"
    (other / "exports").mkdir(parents=True)
    base = ["--root", str(other), "--config", str(config), "train"]
    assert cli.main([*base, "--checkpoint", str(phase7), "--device", "cpu"]) == 1
    assert "No matching export" in capsys.readouterr().err

    shutil.copytree(path, other / "exports" / path.name)
    args = [*base, "--checkpoint", str(phase7), "--device", "cpu"]
    assert cli.main([*args, "--data", path.name]) == 0
    text = capsys.readouterr().out
    assert "primary_strategy" in text
    assert cli.main([*base, "--resume"]) == 0  # Nothing is trained again.
    assert cli.main([*base, "--run", "x"]) == 1
    run = protocol.find(other / "experiments")
    assert json.loads((run / "selection.json").read_text())["evidence"]


def test_state_fingerprint_changes_with_training(trained):
    run, results = trained
    for r in results:
        assert r["last"]["model_fingerprint"] != r["initial_fingerprint"]
        saved = load_checkpoint(run / "runs" / r["name"] / "best.pt")
        assert (
            state_fingerprint(saved.model.state_dict())
            == (r["best"]["model_fingerprint"])
        )
    assert replace(PLAN, epochs=3).config("scratch", 1).training.t_max == 3


@pytest.fixture(scope="module")
def measured(world, trained):
    store, _, _ = world
    run, _ = trained
    selection.freeze(run)
    campaign.measure(run, store.root, device="cpu")
    return run


def test_report_needs_no_model(measured, monkeypatch):
    monkeypatch.setattr(campaign, "reserved_boards", lambda p: 1 / 0)
    monkeypatch.setattr(campaign, "networks", lambda *a: 1 / 0)
    speed = {f"{n} cpu": dict(board=dict(median_ms=1.5)) for n in ("model_c",)}
    io.write(measured / "benchmark.json", dict(methods=speed))
    folder = reporting.report(measured)
    text = (folder / "report.md").read_text(encoding="utf8")
    assert "Model C (genel)" in text and "1,50 ms (CPU)" in text
    assert "ölçülmedi" in text
    charts = {p.name for p in (folder / "charts").glob("*.png")}
    assert {
        "training_curves.png",
        "validation_curves.png",
        "seed_comparison.png",
        "method_comparison.png",
        "class_recall.png",
    } <= charts
    assert len(list((folder / "boards").glob("*.png"))) == 2
    assert (folder / "incorrect_model_c.png").is_file()
    assert (folder / "comparison.csv").is_file() and (
        folder / "per_board.csv"
    ).is_file()
    assert reporting.title("scratch_seed42") == "Sıfırdan eğitim, tohum 42"


def test_report_before_the_campaign(trained, tmp_path):
    run = tmp_path / trained[0].name
    ignore = shutil.ignore_patterns("*.pt", "final", "report")
    shutil.copytree(trained[0], run, ignore=ignore)
    (run / "selection.json").unlink(missing_ok=True)
    with pytest.raises(ValueError, match="not frozen"):
        reporting.report(run)
    assert (run / "report/charts/training_curves.png").is_file()


def test_inspector_uses_stored_predictions(measured, monkeypatch, capsys):
    view = viewer.Inspector(measured)
    primary = campaign.cached(measured)["primary"]
    assert view.name == primary and view.draw().shape == (760, 1330, 3)
    seen = set()
    for keys in ("", "v", "v", "v", "f", "b", "v", "v", "v", "b", "x", "n", "a", "m"):
        for key in keys:
            assert view.key(key)
        seen.add(view.draw().tobytes())
    assert len(seen) > 8
    for number, name in enumerate(view.methods, 1):
        view.key(str(number))
        assert view.name == name
        for _ in viewer.VIEWS:
            view.key("v")
            view.draw()
    assert view.click(viewer.LEFT + 60, viewer.TOP + 60) and view.square == 9
    assert not view.click(5, 5) and not view.key("q")
    view.data["detected"] = np.array([False, False])
    view.data[f"{view.name}_automatic"][:] = -1
    view.key("b")
    view.draw()
    assert view.wrong(view.name).all()
    opened = []
    monkeypatch.setattr(viewer, "loop", lambda title, v: opened.append(title))
    root = str(measured.parent.parent)
    assert cli.main(["--root", root, "results", "--run", measured.name]) == 0
    assert opened == [viewer.WINDOW]
    assert cli.main(["--root", root, "report"]) == 0
    assert "report" in capsys.readouterr().out
