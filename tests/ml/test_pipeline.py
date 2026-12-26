"""Data adapters, optimization checks, tools and commands on synthetic squares."""

import json
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from chessvision import cli
from chessvision.augmentation.loader import Dataset as SquareSource
from chessvision.augmentation.presets import preset
from chessvision.ml import cli as model_cli
from chessvision.ml.core.configuration import DataConfig, MLConfig, ModelConfig
from chessvision.ml.data.dataloader import close_loader, make_loader
from chessvision.ml.data.torch_dataset import (
    CachedSource,
    balanced_indices,
    open_split,
    stack,
)
from chessvision.ml.diagnostics import benchmark, inspector
from chessvision.ml.diagnostics import visualization as v
from chessvision.ml.diagnostics.gradients import gradient_check, overfit
from chessvision.ml.models.registry import build_model

CONFIG = MLConfig(model=ModelConfig(channels=(4, 6, 8, 10)))


@pytest.fixture
def train(squares):
    root, audit = squares
    return open_split(root, augmentation="strong", output=audit)


@pytest.fixture
def clean(squares):
    root, audit = squares
    return open_split(root, augmentation="none", output=audit).source


def collect(loader, epoch):
    loader.sampler.set_epoch(epoch)
    batches = list(loader)
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


def test_sample_contract_matches_phase_5(train, squares):
    image, label = train[0]
    assert image.shape == (3, 64, 64) and image.dtype == torch.float32
    assert label.shape == () and label.dtype == torch.long
    root, audit = squares
    phase5 = SquareSource(root, output=audit, config=preset("strong"))
    for epoch in (0, 3):
        expected, y = next(phase5.batches(26, epoch=epoch))
        x, labels = collect(make_loader(train, 8), epoch)
        np.testing.assert_array_equal(x.numpy(), expected)
        np.testing.assert_array_equal(labels.numpy(), y)
    assert len(train) == 26


def test_normalized_once(clean):
    raw = clean.load(0).astype(np.float32) / 255
    expected = (raw - clean.norm.mean) / clean.norm.std
    x, _ = stack(clean, [0])
    np.testing.assert_allclose(x[0].numpy(), expected.transpose(2, 0, 1), atol=1e-6)


def test_split_isolation(squares):
    root, audit = squares
    with pytest.raises(ValueError, match="reserved"):
        open_split(root, "test", output=audit)
    for split in ("validation", "test"):
        data = open_split(
            root, split, augmentation="strong", output=audit, final_evaluation=True
        )
        assert data.source.config.name == "none"
        a, _ = collect(make_loader(data, 5), 0)
        b, _ = collect(make_loader(data, 5), 4)
        assert torch.equal(a, b)  # fixed order, no random transforms
        with pytest.raises(ValueError, match="training"):
            overfit(CONFIG, "cpu", data.source, steps=1)
        with pytest.raises(ValueError, match="training"):
            inspector.Inspector(data.source, CONFIG, "cpu")


@pytest.mark.parametrize("cache", [0, 1])
def test_workers_keep_epoch_and_content(squares, cache):
    root, audit = squares
    single = make_loader(open_split(root, output=audit), 8)
    data = open_split(root, output=audit, cache_mib=cache)
    loader = make_loader(data, 8, 2, prefetch=3)
    try:
        for epoch in (0, 1, 5):
            x, y = collect(loader, epoch)
            expected, labels = collect(single, epoch)
            assert torch.equal(x, expected) and torch.equal(y, labels)
        if cache:
            assert data.source.cached == 26 and data.source.ready.all()
    finally:
        close_loader(loader)


def test_cache_is_bounded_and_protected(squares, monkeypatch):
    root, audit = squares
    monkeypatch.setattr("chessvision.ml.data.torch_dataset.PIXELS", 2**20 // 5)
    monkeypatch.setattr("chessvision.ml.data.torch_dataset.MASK", 0)
    source = CachedSource(root, output=audit, cache_mib=1)
    assert source.cached == 5
    first = source.load(0)
    first[:] = 0
    assert source.load(0).any()
    np.testing.assert_array_equal(source.load(7), SquareSource.load(source, 7))
    assert source.ready.sum() == 1


def test_sampler_and_balance(train, clean):
    loader = make_loader(train, 4, limit=6)
    assert len(loader) == 2 and len(loader.sampler) == 6
    assert len(make_loader(train, 8, drop_last=True)) == 3
    with pytest.raises(ValueError):
        loader.sampler.set_epoch(-1)
    ids = balanced_indices(clean, 2)
    assert sorted(clean.rows[i]["class_id"] for i in ids) == sorted([*range(13)] * 2)
    assert ids == balanced_indices(clean, 2)
    with pytest.raises(ValueError):
        balanced_indices(clean, 0)
    with pytest.raises(ValueError, match="only"):
        balanced_indices(clean, 3)
    close_loader(loader)


def test_gradient_flow(clean):
    x, y = stack(clean, balanced_indices(clean, 1))
    report = gradient_check(CONFIG, "cpu", x, y)
    assert report["passed"] and report["baseline_unchanged"]
    assert len(report["parameters"]) == 26
    assert report["loss"] == pytest.approx(report["uniform_loss"], abs=0.1)
    assert v.gradient_card(report).ndim == 3


def test_tiny_subset_is_repeatable(clean, train):
    config = MLConfig(model=ModelConfig(channels=(8, 16, 32, 32)))
    a, model = overfit(config, "cpu", clean, per_class=1, steps=60, lr=0.01)
    b, _ = overfit(config, "cpu", clean, per_class=1, steps=60, lr=0.01)
    assert a["history"] == b["history"]
    assert a["history"][-1]["loss"] < a["history"][0]["loss"] / 3
    assert a["peak_vram_mib"] is None and not model.training
    assert v.learning_card(a).shape == (760, 1130, 3)
    with pytest.raises(ValueError, match="augmentation"):
        overfit(CONFIG, "cpu", train.source)
    with pytest.raises(ValueError, match="Steps"):
        overfit(CONFIG, "cpu", clean, steps=0)


def test_benchmarks(squares, monkeypatch):
    root, audit = squares
    report = benchmark.benchmark_model(CONFIG, "cpu", (2,), budget=0)
    row = report["rows"][0]
    assert row["finite"] and row["inference"]["repeats"] == 5
    with pytest.raises(ValueError):
        benchmark.benchmark_model(CONFIG, "cpu", (2,), amp=True)
    rows = benchmark.benchmark_loader(
        root, CONFIG, "cpu", workers=(0,), sizes=(8,), samples=16, output=audit
    )
    assert rows[0]["images"] == 16 and rows[0]["first_epoch_s"] is None
    config = MLConfig(CONFIG.model, data=DataConfig(batch_size=8, cache_mib=1))
    result = benchmark.benchmark_end_to_end(root, config, "cpu", output=audit)
    assert result["images"] == 26

    def full(*_, **__):
        raise torch.OutOfMemoryError("full")

    monkeypatch.setattr(benchmark, "timed", full)
    rows = benchmark.benchmark_model(CONFIG, "cpu", (2,))["rows"]
    assert rows == [dict(batch=2, status="out of memory")]


def test_hooks_are_removed_after_errors():
    model = build_model(CONFIG.model)
    with pytest.raises(ValueError):
        with v.capture(model):
            model(torch.zeros(1))
    assert not any(m._forward_hooks for m in model.modules())
    assert not v.scaled(np.ones((2, 2))).any()


def test_inspector(clean, monkeypatch):
    monkeypatch.setattr(
        inspector,
        "overfit",
        lambda config, *_: ({}, build_model(config.model, 1).eval()),
    )
    view = inspector.Inspector(clean, CONFIG, "cpu")
    for key in "12345678":
        assert view.key(key) and view.draw().shape == (790, 1240, 3)
    assert view.note == v.RANDOM
    assert view.key("w") and view.note == v.SANITY
    assert view.key("w") and view.note == v.RANDOM
    before = clean.rows[view.indices[view.index]]["class_id"]
    view.key("c")
    assert clean.rows[view.indices[view.index]]["class_id"] == (before + 1) % 13
    view.key("n")
    view.key("a")
    saved = []
    monkeypatch.setattr(inspector.io, "save_image", lambda *a: saved.append(a))
    assert view.key("s") and len(saved) == 1
    assert not view.key("q")
    assert inspector.Inspector(clean, CONFIG, "cpu", "sanity").weights == "sanity"
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *_: ord("q"))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    inspector.inspect(clean, CONFIG, "cpu")
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 0)
    inspector.inspect(clean, CONFIG, "cpu")


@pytest.fixture
def run(squares, tmp_path):
    root, audit = squares
    config = tmp_path / "small.yaml"
    config.write_text("model: {channels: [4, 6, 8, 10]}", "utf8")

    def call(action, *extra):
        return cli.main(
            ["model", action, "--dataset", str(root), "--audit", str(audit)]
            + ["--output", str(tmp_path / "out"), "--device", "cpu"]
            + ["--config", str(config), *extra]
        )

    return call


def test_commands(run, tmp_path, capsys, monkeypatch):
    out = tmp_path / "out"
    assert run("info") == 0
    assert run("summary", "--batch-size", "2") == 0
    assert "block1.conv1" in capsys.readouterr().out
    assert json.loads((out / "summary.json").read_text())["batch_size"] == 2
    assert run("check-device") == 0
    assert run("forward-test", "--batch-size", "1,4") == 0
    assert run("forward-test", "--batch-size", "1", "--synthetic-only") == 0
    assert run("gradient-check", "--seed", "3") == 0
    # One step cannot reach 95 percent, which must be reported as a failure.
    assert run("sanity-check", "--per-class", "2", "--steps", "1") == 1
    assert run("benchmark", "--batch-size", "2", "--budget", "0") == 0
    assert run("benchmark", "--end-to-end", "--cache-mib", "1", "--workers", "0") == 0
    loader = ("--batch-size", "8", "--samples", "8", "--no-pin", "--no-persistent")
    assert run("benchmark-loader", "--workers", "0", *loader) == 0
    monkeypatch.setattr(inspector, "inspect", lambda *_: None)
    assert run("inspect", "--workers", "0") == 0


def test_visualize_command(run, tmp_path, monkeypatch):
    original = overfit

    def tiny(config, device, source, **_):
        return original(config, device, source, per_class=1, steps=2)

    monkeypatch.setattr("chessvision.ml.diagnostics.gradients.overfit", tiny)
    assert run("visualize", "--steps", "2") == 0
    assert len(list((tmp_path / "out/images").glob("*.png"))) == 16


def test_command_errors(run, squares, capsys, monkeypatch):
    assert run("summary", "--seed", "-1") == 1
    assert run("gradient-check", "--dataset", "missing") == 1
    assert run("info", "--output", str(squares[0] / "x")) == 1
    with pytest.raises(SystemExit):
        run("benchmark", "--batch-size", "a")

    def missing(_):
        raise ModuleNotFoundError("no torch", name="torch")

    monkeypatch.setattr(model_cli, "run", missing)
    assert run("info") == 1
    assert "PyTorch is missing" in capsys.readouterr().err

    def stop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(model_cli, "run", stop)
    assert run("info") == 130


def test_other_commands_do_not_import_torch():
    code = (
        "import sys; import chessvision.cli, chessvision.dataset.cli, "
        "chessvision.augmentation.cli, chessvision.ml.cli, "
        "chessvision.ml.training.cli, "
        "chessvision.ml.core.configuration; sys.exit('torch' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
