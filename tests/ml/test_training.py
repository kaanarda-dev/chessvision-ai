import csv
import io as io_module
import json
import os
import shutil
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from chessvision.dataset import manifest as io
from chessvision.ml.core.checkpoints import load_checkpoint
from chessvision.ml.core.configuration import MLConfig, TrainingConfig, load_ml_config
from chessvision.ml.data.torch_dataset import open_split
from chessvision.ml.models.registry import build_model
from chessvision.ml.training import experiment as ex
from chessvision.ml.training import final_test, runner
from chessvision.ml.training.analysis import (
    collect,
    error_groups,
    paired_difference,
    rejection_correlation,
)
from chessvision.ml.training.cli import configure, main, parser
from chessvision.ml.training.metrics import (
    confusion_matrix,
    early_stop_epoch,
    selection_key,
    summarize,
)
from chessvision.ml.training.monitoring import Dashboard, GpuSampler
from chessvision.ml.training.optimizer import build_optimizer, parameter_groups
from chessvision.ml.training.reporting import report
from chessvision.ml.training.trainer import (
    NonFiniteError,
    TracedSquares,
    evaluate,
    train_epoch,
)

CPU = torch.device("cpu")
# Everything here can legally differ between two identical runs.
TIMING = ("seconds", "images_s", "gpu_", "cpu_", "_mib")


def small_config(epochs=3, batch=8):
    """The real network on disposable data, on the CPU without workers."""
    c = MLConfig()
    return replace(
        c,
        data=replace(c.data, batch_size=batch, num_workers=0, cache_mib=8),
        device=replace(c.device, target="cpu"),
        training=replace(c.training, epochs=epochs, t_max=epochs),
    )


def stable(history):
    return [
        {k: v for k, v in row.items() if not any(t in k for t in TIMING)}
        for row in history
    ]


@pytest.fixture(scope="module")
def finished(squares, tmp_path_factory):
    """One uninterrupted run of all three experiments."""
    root = tmp_path_factory.mktemp("runs")
    run = runner.create_run(root, squares[0], small_config(), "ABC", squares[1])
    runner.run_planned(run)
    return run


# Optimizer and schedule


def test_every_parameter_has_one_weight_decay_rule():
    model = build_model(MLConfig().model, 1)
    decay, exempt = parameter_groups(model, 1e-4)
    assert decay["weight_decay"] == 1e-4 and exempt["weight_decay"] == 0
    modules = dict(model.named_modules())
    for name in decay["parameter_names"]:
        owner, _, leaf = name.rpartition(".")
        assert leaf == "weight" and isinstance(modules[owner], (nn.Conv2d, nn.Linear))
    for name in exempt["parameter_names"]:
        owner, _, leaf = name.rpartition(".")
        assert leaf == "bias" or isinstance(modules[owner], nn.BatchNorm2d)
    names = decay["parameter_names"] + exempt["parameter_names"]
    assert sorted(names) == sorted(n for n, _ in model.named_parameters())


def test_unknown_and_shared_parameters_are_rejected():
    with pytest.raises(ValueError, match="No weight decay rule"):
        parameter_groups(nn.Sequential(nn.PReLU()), 0.1)
    first, second = nn.Linear(2, 2), nn.Linear(2, 2)
    second.weight = first.weight
    with pytest.raises(ValueError, match="exactly one"):
        parameter_groups(nn.Sequential(first, second), 0.1)
    frozen = nn.Linear(2, 2)
    frozen.bias.requires_grad_(False)
    assert parameter_groups(frozen, 0.1)[1]["params"] == []


def test_weight_decay_moves_only_decayed_weights():
    """With zero gradients AdamW applies exactly w * (1 - lr * decay)."""
    model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    model[1].__class__ = nn.BatchNorm2d
    before = deepcopy(model.state_dict())
    config = TrainingConfig(learning_rate=0.1, weight_decay=0.5)
    optimizer, _, _ = build_optimizer(model, config)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    after = model.state_dict()
    torch.testing.assert_close(after["0.weight"], before["0.weight"] * 0.95)
    for name in ("0.bias", "1.weight", "1.bias"):
        assert torch.equal(after[name], before[name])


def test_cosine_schedule_matches_formula():
    model = nn.Linear(2, 2)
    optimizer, scheduler, _ = build_optimizer(model, TrainingConfig())
    rates = []
    for _ in range(30):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    k = np.arange(30)
    expected = 1e-5 + (1e-3 - 1e-5) * (1 + np.cos(np.pi * k / 30)) / 2
    np.testing.assert_allclose(rates, expected, rtol=1e-9)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(1e-5)


def test_training_configuration_is_strict():
    for bad in (
        dict(epochs=0),
        dict(learning_rate=0),
        dict(weight_decay=-1),
        dict(eta_min=1),
        dict(label_smoothing=1),
        dict(gradient_clipping=0),
    ):
        with pytest.raises(ValueError):
            TrainingConfig(**bad)
    approved = load_ml_config()
    assert approved.training == TrainingConfig()
    assert (approved.data.batch_size, approved.data.num_workers) == (64, 4)
    assert approved.data.cache_mib == 128
    assert not approved.device.mixed_precision and not approved.device.tf32


# Metrics


def test_metrics_by_hand():
    # Class 0: 2 of 3 found. Class 1: 1 of 1 found, with one false positive.
    matrix = confusion_matrix([0, 0, 0, 1], [0, 0, 1, 1])
    assert matrix[0, 0] == 2 and matrix[0, 1] == 1 and matrix[1, 1] == 1
    s = summarize(matrix)
    assert s["accuracy"] == 0.75
    first, second = s["classes"][:2]
    assert (first["precision"], first["recall"]) == (1, pytest.approx(2 / 3))
    assert (second["precision"], second["recall"]) == (0.5, 1)
    assert first["f1"] == pytest.approx(0.8) and second["f1"] == pytest.approx(2 / 3)
    assert s["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert s["weighted_f1"] == pytest.approx((3 * 0.8 + 2 / 3) / 4)
    assert (first["missed"], second["false_positives"]) == (1, 1)
    assert s["groups"]["empty"]["errors"] == 1 and s["groups"]["black"]["support"] == 0


def test_metrics_edge_cases():
    assert summarize(np.zeros((13, 13), int))["accuracy"] == 0
    wrong = summarize(confusion_matrix([2], [3]))
    assert wrong["macro_f1"] == 0 and wrong["classes"][3]["precision"] == 0
    with pytest.raises(ValueError):
        confusion_matrix([0], [0, 1])
    with pytest.raises(ValueError):
        confusion_matrix([13], [0])


def row(epoch, f1, loss, accuracy=0.5):
    return dict(epoch=epoch, val_macro_f1=f1, val_loss=loss, val_accuracy=accuracy)


def test_selection_order_and_early_stop_advice():
    rows = [row(1, 0.9, 0.3), row(2, 0.9, 0.2), row(3, 0.9, 0.2), row(4, 0.8, 0.1)]
    assert max(rows, key=selection_key)["epoch"] == 2
    assert max([*rows, row(5, 0.9, 0.2, 0.6)], key=selection_key)["epoch"] == 5
    assert early_stop_epoch(rows, patience=2) == 4
    assert early_stop_epoch(rows, patience=3) is None


# Loops


class Bias(nn.Module):
    """Ignore pixels, so the expected loss can be computed by hand."""

    def __init__(self, value=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.full((13,), value))

    def forward(self, x):
        return self.weight.expand(len(x), 13)


def batches(*labels):
    return [
        (torch.zeros(len(y), 3, 2, 2), torch.tensor(y), torch.zeros(len(y), 4).long())
        for y in labels
    ]


def test_loss_is_weighted_by_samples():
    """Batches of 3 and 1 must not count equally."""
    model = Bias()
    with torch.no_grad():
        model.weight[0] = 2.0
    logits = model.weight.detach()
    values = [
        nn.functional.cross_entropy(logits, torch.tensor(y)) for y in (0, 0, 0, 1)
    ]
    expected = float(torch.stack(values).mean())
    out = evaluate(model, batches([0, 0, 0], [1]), CPU)
    assert out["loss"] == pytest.approx(expected)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    fit = train_epoch(model, batches([0, 0, 0], [1]), optimizer, MLConfig(), CPU)
    assert fit["loss"] == pytest.approx(expected)
    assert fit["accuracy"] == 0.75
    assert (fit["samples"], fit["batches"]) == (4, 2)


def test_evaluation_changes_nothing():
    model = build_model(MLConfig().model, 1).train()
    before = deepcopy(model.state_dict())
    data = [(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3]))]
    first, second = evaluate(model, data, CPU), evaluate(model, data, CPU)
    assert model.training and torch.equal(first["logits"], second["logits"])
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_non_finite_values_never_reach_the_weights():
    model = Bias()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    with torch.no_grad():
        model.weight[0] = float("nan")
    before = model.weight.detach().clone()
    with pytest.raises(NonFiniteError, match="Loss"):
        train_epoch(model, batches([1]), optimizer, MLConfig(), CPU)
    assert torch.equal(model.weight.detach(), before) or before.isnan().any()
    assert model.weight[1:].eq(0).all()
    with pytest.raises(NonFiniteError, match="Validation"):
        evaluate(model, batches([1]), CPU)

    model = Bias()
    model.weight.register_hook(lambda g: g * float("inf"))
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    with pytest.raises(NonFiniteError, match="Gradient"):
        train_epoch(model, batches([1]), optimizer, MLConfig(), CPU)
    assert model.weight.eq(0).all()
    with pytest.raises(ValueError, match="empty"):
        train_epoch(model, [], optimizer, MLConfig(), CPU)


def test_optional_clipping_limits_the_update():
    model = Bias()
    config = replace(MLConfig(), training=TrainingConfig(gradient_clipping=0.01))
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    fit = train_epoch(model, batches([1]), optimizer, config, CPU)
    assert fit["gradient_norm_mean"] > 0.5
    assert model.weight.detach().norm() == pytest.approx(0.01, rel=1e-3)


# Controlled comparison


def test_experiments_change_only_augmentation():
    base = MLConfig()
    configs = [ex.with_experiment(base, e).to_dict() for e in ex.EXPERIMENTS.values()]
    assert [c["data"].pop("augmentation") for c in configs] == [
        "none",
        "light",
        "standard",
    ]
    assert configs[0] == configs[1] == configs[2]


def test_profiles_share_order_and_labels(squares):
    seen = []
    for profile in ("none", "standard"):
        source = open_split(
            squares[0], "train", augmentation=profile, output=squares[1]
        ).source
        data = TracedSquares(source)
        order = [int(i) for i in source.order(2)]
        items = [data[(2, i)] for i in order[:6]]
        seen.append((order, [int(y) for _, y, _ in items], items))
    assert seen[0][:2] == seen[1][:2]
    assert all(t[1] == 0 and t[2] == 0 for _, _, t in seen[0][2])
    changed = [
        not torch.equal(a[0], b[0]) for a, b in zip(seen[0][2], seen[1][2], strict=True)
    ]
    assert any(changed)


def test_named_streams_are_independent():
    values = {ex.stream_seed(42, "training", e) for e in range(30)}
    assert len(values) == 30 and ex.stream_seed(42, "other", 1) not in values
    assert ex.stream_seed(42, "training", 1) == ex.stream_seed(42, "training", 1)


def test_run_contents_and_isolation(finished):
    info = io.read(finished / "run.json")
    initial = load_checkpoint(
        finished / "shared_initialization/initial.pt", kind="diagnostic"
    )
    weights = initial.model.state_dict()
    assert ex.state_fingerprint(weights) == info["initial_fingerprint"]
    result = collect(finished)
    assert result["checks"]["same_sample_order"]
    assert result["checks"]["distinct_epoch_orders"]
    finals = set()
    for key, item in result["experiments"].items():
        folder = item["folder"]
        for name in ("best.pt", "last.pt", "config.yaml", "history.csv"):
            assert (folder / name).is_file()
        saved = load_checkpoint(folder / "best.pt", kind="trained")
        record = saved.data["training"]
        assert record["initial_fingerprint"] == info["initial_fingerprint"]
        history = item["history"]
        assert [r["epoch"] for r in history] == [1, 2, 3]
        best = max(history, key=selection_key)["epoch"]
        assert item["metrics"]["best"]["epoch"] == saved.data["epoch"] == best
        assert item["metrics"]["last"]["epoch"] == 3
        assert history[0]["train_samples"] == 26 and history[0]["train_batches"] == 4
        assert len(item["predictions"]) == 13
        finals.add(record["model_fingerprint"])
        assert (item["rejections"]["all"]["unchanged"] == 78) == (key == "A")
    assert len(finals) == 3


def test_completed_experiment_is_not_repeated(finished, monkeypatch):
    monkeypatch.setattr(runner, "_fit", lambda *a: pytest.fail("trained again"))
    before = (finished / "A_none/last.pt").stat().st_mtime_ns
    assert len(runner.run_planned(finished)) == 3
    assert (finished / "A_none/last.pt").stat().st_mtime_ns == before


def test_test_split_is_never_opened(squares, tmp_path, monkeypatch):
    # The first use of any dataset verifies every file once. That integrity check
    # is separate from training, so finish it before recording what is read.
    open_split(squares[0], "train", augmentation="none", output=squares[1])
    opened = []
    original = runner.open_split

    def spy(root, split, **options):
        assert not options.get("final_evaluation")
        opened.append(split)
        return original(root, split, **options)

    loaded = []
    read = io.image
    monkeypatch.setattr(runner, "open_split", spy)
    monkeypatch.setattr(io, "image", lambda p: loaded.append(str(p)) or read(p))
    run = runner.create_run(tmp_path, squares[0], small_config(1), "A", squares[1])
    runner.run_planned(run)
    assert set(opened) == {"train", "validation"}
    test = str(squares[0] / "test")
    assert loaded and not any(p.startswith(test) for p in loaded)


# Recovery


class Stop(Dashboard):
    """Interrupt in the middle of a chosen epoch."""

    def __init__(self, epoch):
        super().__init__()
        self.stop = epoch

    def batch(self, epoch, index, *rest):
        if epoch == self.stop and index == 2:
            raise KeyboardInterrupt


@pytest.mark.parametrize("epoch", (1, 3))
def test_resume_equals_uninterrupted(squares, finished, tmp_path, epoch):
    run = runner.create_run(tmp_path, squares[0], small_config(), "C", squares[1])
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(run, "C", dashboard=Stop(epoch))
    folder = run / "C_standard"
    status = ex.read_status(folder)
    assert (status["state"], status["epoch"]) == ("interrupted", epoch - 1)
    if epoch > 1:
        # As if the process had died after the checkpoint and before the log.
        (folder / "history.json").write_text("[]")
    runner.run_experiment(run, "C")
    whole = finished / "C_standard"
    a, b = (io.read(p / "history.json") for p in (folder, whole))
    assert stable(a) == stable(b) and len(a) == 3
    for name in ("best.pt", "last.pt"):
        first, second = (
            load_checkpoint(p / name, kind="trained") for p in (folder, whole)
        )
        assert ex.state_fingerprint(first.model.state_dict()) == ex.state_fingerprint(
            second.model.state_dict()
        )
    states = [
        load_checkpoint(p / "last.pt", kind="trained").data["optimizer"]["state"]
        for p in (folder, whole)
    ]
    for key, value in states[0].items():
        for name, tensor in value.items():
            assert torch.equal(tensor, states[1][key][name])


def test_failures_are_recorded_and_wrong_checkpoints_rejected(
    squares, finished, tmp_path, monkeypatch
):
    run = runner.create_run(tmp_path, squares[0], small_config(1), "AB", squares[1])
    folder = run / "A_none"
    folder.mkdir()
    (folder / "last.pt").write_bytes((finished / "A_none/last.pt").read_bytes())
    with pytest.raises(ValueError, match="different configuration"):
        runner.run_experiment(run, "A")
    assert ex.read_status(folder)["state"] == "failed"

    path = run / "run.json"
    info = io.read(path)
    io.write(path, dict(info, initial_fingerprint="0" * 64))
    with pytest.raises(ValueError, match="initial weights"):
        runner.run_experiment(run, "B")


def test_training_lock(tmp_path):
    with ex.training_lock(tmp_path):
        with pytest.raises(ValueError, match="already runs"):
            with ex.training_lock(tmp_path):
                pass
    assert not (tmp_path / "training.lock").exists()
    (tmp_path / "training.lock").write_text(
        json.dumps(dict(pid=os.getpid(), started=0))
    )
    with ex.training_lock(tmp_path):
        pass
    with pytest.raises(OSError, match="free"):
        ex.check_disk(tmp_path, 2**70)


# Analysis and reports


def prediction(i, true, predicted, p=0.95):
    return dict(
        sample_id=str(i),
        true=true,
        predicted=predicted,
        true_id=0 if true == "empty" else 1,
        predicted_id=0 if predicted == "empty" else 1,
        correct=int(true == predicted),
        probability=p,
        margin=p,
    )


def test_error_groups_and_paired_test():
    rows = [
        prediction(0, "white_bishop", "white_pawn"),
        prediction(1, "white_king", "black_king", 0.5),
        prediction(2, "black_queen", "black_king"),
        prediction(3, "empty", "white_pawn"),
        prediction(4, "empty", "empty", 0.6),
        prediction(5, "black_bishop", "white_pawn"),
    ]
    sizes = {k: len(v) for k, v in error_groups(rows).items()}
    assert sizes == dict(
        incorrect=5,
        high_confidence_incorrect=4,
        low_confidence_correct=1,
        white_black=2,
        bishop_pawn=1,
        king_queen=1,
        empty_occupied=1,
    )
    other = [dict(r, correct=1) for r in rows]
    pair = paired_difference(rows, other)
    assert (pair["only_first"], pair["only_second"]) == (0, 5)
    assert pair["p_value"] == pytest.approx(2 / 32)
    assert paired_difference(rows, rows)["p_value"] == 1
    with pytest.raises(ValueError):
        paired_difference(rows, other[1:])


def test_correlation_without_variation(finished):
    result = collect(finished)["experiments"]["A"]
    value = rejection_correlation(
        result["rejections"], result["metrics"]["best"]["validation"]
    )
    assert value["pearson_r"] is None


def test_report_files(finished):
    path = report(finished)
    text = path.read_text("utf8")
    assert "Tek tohum" in text and "| Ölçüt | NONE | LIGHT | STANDARD |" in text
    assert len(list((finished / "comparison/plots").glob("*.png"))) >= 9
    assert (finished / "comparison/plots/rejections.png").is_file()
    for spec in ex.EXPERIMENTS.values():
        folder = finished / spec.folder
        assert len(list((folder / "plots").glob("*.png"))) == 11
        counts = io.read(folder / "errors/counts.json")
        shown = {p.stem for p in (folder / "errors").glob("*.png")}
        assert shown == {k for k, n in counts.items() if n}
    with (finished / "comparison/comparison.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["experiment"] for r in rows] == ["A", "B", "C"]
    summary = io.read(finished / "comparison/summary.json")
    assert summary["split"] == "validation" and summary["candidate"] in "ABC"


def test_incomparable_runs_are_rejected(finished, tmp_path):
    copy = tmp_path / finished.name
    shutil.copytree(finished, copy)
    path = copy / "B_light/history.json"
    history = io.read(path)
    history[0]["order_sha256"] = "x"
    io.write(path, history)
    with pytest.raises(ValueError, match="not comparable"):
        collect(copy)


def test_dashboard_and_sampler(capsys):
    board = Dashboard()
    board.start("baseline_none", 1, 3, small_config(), 0)
    board.batch(1, 1, 4, 2.5, 0.1, 100.0, 0.0, 1e-3)
    out = capsys.readouterr().out
    assert "baseline_none" in out
    sampler = GpuSampler(False)
    assert all(v is None for v in sampler.take().values())
    sampler.close()


# Command line


def test_cli_train_status_compare_report(squares, tmp_path, capsys):
    config = tmp_path / "ml.yaml"
    config.write_text("data: {num_workers: 0, cache_mib: 8}\n")
    out = ("--output", str(tmp_path / "runs"))
    options = ("--device", "cpu", "--epochs", "1", "--batch-size", "8", "--seed", "3")
    data = ("--dataset", str(squares[0]), "--audit", str(squares[1]))
    code = main(["--experiment", "A", *options, *data, "--config", str(config), *out])
    assert code == 0
    run = ex.runs(tmp_path / "runs")[0]
    stored = io.read(run / "run.json")["config"]
    assert stored["training"]["epochs"] == stored["training"]["t_max"] == 1
    assert stored["experiment"]["seed"] == 3 and stored["data"]["num_workers"] == 0
    capsys.readouterr()
    assert main(["--status", *out]) == 0
    assert "completed (epoch 1)" in capsys.readouterr().out
    assert main(["--compare", "--run", run.name, *out]) == 0
    assert "| Ölçüt | NONE |" in capsys.readouterr().out
    assert main(["--report", *out]) == 0
    assert main(["--resume", run.name, *out]) == 0


def test_cli_errors_and_interruption(squares, tmp_path, monkeypatch, capsys):
    out = ("--output", str(tmp_path / "runs"))
    assert main(["--report", *out]) == 1
    assert main(["--resume", "../x", *out]) == 1
    assert main(["--resume", "x", "--epochs", "2", *out]) == 1
    assert "keeps its settings" in capsys.readouterr().err
    assert main(["--status", "--output", str(squares[0] / "runs")]) == 1
    assert main(["--all", "--dataset", "missing", *out]) == 1
    for bad in ([], ["--all", "--status"], ["--experiment", "D"]):
        with pytest.raises(SystemExit):
            main(bad)

    def stop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "run_planned", stop)
    monkeypatch.setattr(runner, "create_run", lambda *a: SimpleNamespace(name="r1"))
    assert main(["--all", "--dataset", str(squares[0]), *out]) == 130
    assert "--resume r1" in capsys.readouterr().out


def test_cli_defaults_keep_the_approved_configuration():
    args = parser().parse_args(["--all"])
    assert configure(args) == load_ml_config()


def test_live_line_is_replaced_by_epoch_text():
    class Terminal(io_module.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    board = Dashboard(stream, interval=0)
    board.start("baseline_light", 2, 3, small_config(), 1)
    board.batch(2, 3, 72, 0.5, 0.9, 1500.0, 0.8, 1e-3)
    board.write("done")
    text = stream.getvalue()
    assert "devam: epoch 2" in text and "batch 3/72" in text
    assert text.endswith("\rdone\n")


def test_gpu_samples_are_summarized_and_cleared(monkeypatch):
    lines = "50, 400, 30.5, 60\n[N/A], 1, 2, 3\n70, 410, 40.5, 65\n"
    ended = []
    process = SimpleNamespace(
        stdout=io_module.StringIO(lines),
        terminate=lambda: ended.append(1),
        wait=lambda _: 0,
    )
    monkeypatch.setattr(
        "chessvision.ml.training.monitoring.subprocess.Popen", lambda *a, **k: process
    )
    sampler = GpuSampler()
    for _ in range(100):
        if len(sampler.samples) == 2:
            break
        time.sleep(0.01)
    assert sampler.take() == dict(gpu_util_percent=60, gpu_power_w=35.5, gpu_temp_c=65)
    assert sampler.take()["gpu_util_percent"] is None
    sampler.close()
    assert ended == [1]


# Final test. Only the disposable fixture is opened here, never the pilot.


def test_final_test_runs_once_with_the_selected_model(
    squares, finished, tmp_path, monkeypatch, capsys
):
    root = tmp_path / "runs"
    run = root / finished.name
    shutil.copytree(finished, run)
    chosen = collect(run)["candidate"]
    other = "A" if chosen != "A" else "B"
    base = ("--output", str(root), "--device", "cpu")
    assert main(["--final-test", chosen, *base]) == 1
    assert main(["--final-test", other, "--run", run.name, *base]) == 1
    assert "selection rule chose" in capsys.readouterr().err
    assert not (run / "final_test").exists()

    assert main(["--final-test", chosen, "--run", run.name, *base]) == 0
    folder = run / "final_test"
    result = io.read(folder / "result.json")
    with (folder / "test_predictions.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 13 and all(r["path"].startswith("test/") for r in rows)
    assert result["errors"] == sum(r["correct"] == "0" for r in rows)
    assert io.read(folder / "protocol.json")["experiment"] == chosen
    assert len(list((folder / "plots").glob("*.png"))) == 2
    assert "gerçek ekran başarısı değildir" in (folder / "report.md").read_text("utf8")

    monkeypatch.setattr(
        final_test, "open_split", lambda *a, **k: pytest.fail("opened twice")
    )
    capsys.readouterr()
    assert main(["--final-test", chosen, "--run", run.name, *base]) == 0
    assert "yinelenmedi" in capsys.readouterr().out


def test_final_test_rejects_incomplete_or_changed_models(finished, tmp_path):
    run = tmp_path / finished.name
    shutil.copytree(finished, run)
    chosen = collect(run)["candidate"]
    folder = run / ex.EXPERIMENTS[chosen].folder
    metrics = io.read(folder / "metrics.json")
    metrics["best"]["model_fingerprint"] = "0"
    io.write(folder / "metrics.json", metrics)
    with pytest.raises(ValueError, match="not the model"):
        final_test.run_final_test(run, chosen, "cpu")
    ex.write_status(folder, "interrupted", 2)
    with pytest.raises(ValueError, match="Finish every"):
        final_test.run_final_test(run, chosen, "cpu")
    assert not (run / "final_test").exists()


def test_wilson_interval():
    low, high = final_test.wilson(90, 100)
    assert (low, high) == (
        pytest.approx(0.8256, abs=1e-4),
        pytest.approx(0.9448, abs=1e-4),
    )
    low, high = final_test.wilson(975, 975)
    assert low == pytest.approx(0.99608, abs=1e-5) and high == 1
