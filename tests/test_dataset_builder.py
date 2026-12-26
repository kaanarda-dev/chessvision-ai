"""Disk-based offline integration on small deterministic fixtures."""

import shutil
from dataclasses import replace

import cv2
import numpy as np
import pytest

from chessvision import cli
from chessvision.dataset import cli as dataset_cli
from chessvision.dataset import dataset_builder as builder
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.dataset_inspector import Inspector, inspect
from chessvision.dataset.evaluation import evaluate_boards
from chessvision.dataset.models import Plan
from chessvision.dataset.quality_control import audit
from chessvision.dataset.statistics import reports


def small_plan(n=4):
    return Plan(
        seed=120,
        protocol="style",
        resolutions=(512,),
        quotas={c.name: n for c in CLASSES},
    )


@pytest.fixture(scope="module")
def sample_set(tmp_path_factory):
    root = builder.build(tmp_path_factory.mktemp("offline"), small_plan())
    quality = audit(root)
    assert quality["training_ready"], quality
    reports(root)
    return root


def test_integrity(sample_set):
    root = sample_set
    records = io.rows(root / "manifests/samples.jsonl")
    assert len(records) == 52
    assert len({s["fingerprint"] for s in records}) == 52
    assert all(not s["path"].startswith("/") for s in records)
    summary = io.read(root / "reports/summary.json")
    assert summary["training_samples"] == 26
    assert summary["counts"]["split"] == {"train": 26, "validation": 13, "test": 13}
    pixels = (
        np.stack(
            [
                io.image(root / s["path"])[:, :, ::-1]
                for s in records
                if s["split"] == "train"
            ]
        )
        / 255
    )
    np.testing.assert_allclose(
        summary["training_rgb_mean"], pixels.mean(axis=(0, 1, 2))
    )
    np.testing.assert_allclose(summary["training_rgb_std"], pixels.std(axis=(0, 1, 2)))
    assert len(list((root / "previews/class_samples").glob("*.png"))) == 13
    assert summary["storage_bytes"] == sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file()
    )
    natural = evaluate_boards(root, 1)
    assert sum(natural["natural_counts"].values()) == 64
    assert io.read(root / "reports/leakage_report.json")["isolated"]


def test_resumption(tmp_path, monkeypatch):
    plan = small_plan(2)
    step = builder.Sampler.step

    def interrupt(self, index):
        result = step(self, index)
        if index == 1:
            raise KeyboardInterrupt()
        return result

    monkeypatch.setattr(builder.Sampler, "step", interrupt)
    with pytest.raises(KeyboardInterrupt):
        builder.build(tmp_path, plan)
    folder = next(tmp_path.iterdir())
    assert (folder / ".progress.sqlite").exists() and not (
        folder / "complete.json"
    ).exists()
    with pytest.raises(ValueError):
        builder.build(tmp_path, replace(plan, seed=410), resume=folder)
    monkeypatch.setattr(builder.Sampler, "step", step)
    result = builder.build(tmp_path, plan, resume=folder)
    assert result == folder and audit(result)["training_ready"]
    fresh = builder.build(tmp_path, plan)
    assert fresh != folder

    def content(p):
        return [
            (s["sample_id"], s["fingerprint"], s["split"])
            for s in io.rows(p / "manifests/samples.jsonl")
        ]

    assert content(folder) == content(fresh)
    with pytest.raises(ValueError):
        builder.build(tmp_path, plan, resume=folder)


def test_bounded_search(tmp_path):
    root = builder.build(tmp_path, replace(small_plan(), attempts=1))
    status = audit(root)
    assert not status["training_ready"] and status["shortfall"]


def test_bad_files_and_flags(sample_set, tmp_path):
    root = shutil.copytree(sample_set, tmp_path / sample_set.name)
    samples = io.rows(root / "manifests/samples.jsonl")
    files = [root / r["path"] for r in samples]
    files[0].unlink()
    files[1].write_bytes(b"not png")
    files[2].write_bytes(files[3].read_bytes())
    io.save_image(files[4], np.zeros((64, 64, 4), np.uint8))
    io.save_image(files[5], np.zeros((12, 12, 3), np.uint8))
    (files[6].parent / "orphan.png").write_bytes(files[6].read_bytes())
    status = audit(root)
    assert not status["training_ready"] and status["missing"] and status["orphans"]
    assert status["exact_duplicates"] >= 1
    assert any("alpha" in e for e in status["errors"])
    assert any("Invalid PNG" in e for e in status["errors"])
    with pytest.raises(ValueError):
        io.sample_path(root, dict(path="../escape.png"))


def test_metadata_failures(sample_set, tmp_path):
    root = shutil.copytree(sample_set, tmp_path / sample_set.name)
    m = root / "manifests"
    samples = io.rows(m / "samples.jsonl")
    samples[0]["class_name"] = "unknown"
    samples[1]["index"] = 75
    samples[2]["fen"] = "bad"
    samples[3]["split"] = "invalid"
    io.write_rows(m / "samples.jsonl", samples)
    src = io.rows(m / "sources.jsonl")
    src[-1]["fen"] = "bad"
    src[-2]["split"] = "alien"
    io.write_rows(m / "sources.jsonl", src)
    io.write(m / "classes.json", {})
    status = audit(root)
    assert not status["training_ready"]
    assert "CSV and JSONL disagree" in status["errors"]
    assert "Unverified or missing sources" in status["errors"]
    io.write(m / "dataset_config.yaml", {})
    assert not audit(root)["training_ready"]
    with pytest.raises(ValueError):
        audit(tmp_path / "missing")


def test_inspect(sample_set, tmp_path, monkeypatch):
    root = shutil.copytree(sample_set, tmp_path / sample_set.name)
    path = root / "reports/leakage_report.json"
    rows = io.rows(root / "manifests/samples.jsonl")
    io.write(path, dict(review_pairs=[[rows[0]["sample_id"], rows[1]["sample_id"]]]))
    original = (root / "manifests/samples.jsonl").read_bytes()
    viewer = Inspector(root)
    assert viewer.draw().shape == (736, 1160, 3)
    viewer.key("f")
    assert len(viewer.flags) == 1 and not audit(root)["training_ready"]
    viewer.key("f")
    for key in "ancstyrmdm":
        assert viewer.key(key)
        viewer.draw()
    assert viewer.duplicates and len(viewer.matches) == 1
    viewer.key("c")
    viewer.draw()
    viewer.key("r")
    assert not viewer.key("q")
    assert original == (root / "manifests/samples.jsonl").read_bytes()
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda *args: ord("q"))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    inspect(root)


def test_commands(sample_set, tmp_path, monkeypatch, capsys):
    def run(*args):
        return cli.main(["dataset", *args])

    opts = ["--path", str(sample_set)]
    assert run("stats", "--output", str(sample_set.parent)) == 0
    assert (
        run("stats", "--version", sample_set.name, "--output", str(sample_set.parent))
        == 0
    )
    assert run("stats", "--version", "../bad") == 1
    assert run("stats", "--output", str(tmp_path)) == 1
    assert run("preview", *opts) == 0
    assert run("evaluate-boards", *opts, "--limit", "1") == 0
    assert run("validate", *opts) == 0
    assert run("check-leakage", *opts) == 0
    monkeypatch.setattr(dataset_cli, "inspect", lambda path: None)
    assert run("inspect", *opts) == 0
    assert (
        run(
            "generate",
            "--output",
            str(tmp_path),
            "--max-attempts",
            "1",
            "--quota",
            "empty=5",
        )
        == 1
    )
    monkeypatch.setattr(dataset_cli, "import_export", lambda *args: None)
    assert (
        run("import-export", "demo", "--fen", "supplied", "--orientation", "white") == 0
    )

    def stop(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(dataset_cli, "build", stop)
    assert run("generate") == 130
    assert "Stopped" in capsys.readouterr().err
