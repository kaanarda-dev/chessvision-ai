"""Synthetic generation, headless CLI and quantitative evaluation contracts."""

import csv
import json

import numpy as np
import pytest

from chessvision import cli
from chessvision.detection.evaluation import (
    evaluate,
    generate_samples,
    metrics,
    summarize,
)
from chessvision.detection.synthetic import Scene, random_scene, render_scene


def test_streams_and_annotations(tmp_path):
    a = random_scene(4, "development", True)
    b = random_scene(4, "heldout", True)
    assert a.seed != b.seed
    np.testing.assert_array_equal(render_scene(a), render_scene(a))
    info = a.annotation()
    assert info["bounding_box"] == a.box and info["corners"][0] == a.position
    assert info["square_size"] == a.box[2] / 8
    with pytest.raises(ValueError):
        render_scene(Scene(size=1000))
    with pytest.raises(ValueError):
        generate_samples(tmp_path, 0)


def test_metrics():
    box = (10, 20, 100, 100)
    rows = [
        metrics(box, (13, 24, 100, 100)),
        metrics(None, box),
        metrics(box, None),
        metrics(None, None),
        metrics(box, (200, 200, 100, 100)),
    ]
    assert rows[0]["corner_px"] == 5 and rows[0]["box_px"] == 1.75
    assert rows[-1]["fp"] == rows[-1]["fn"] == 1
    for i, row in enumerate(rows):
        row.update(ms=i + 1, validation_ms=1)
    stats = summarize(rows)
    assert stats["precision"] == stats["recall"] == stats["f1"] == pytest.approx(1 / 3)
    assert stats["p95_ms"] == pytest.approx(4.8)
    assert summarize(rows[1:])["mean_iou"] is None


def test_report(settings):
    result = evaluate(
        settings.root, settings.detection, development=True, positives=4, negatives=4
    )
    assert result["images"] == 8 and result["validation_count"] >= 1
    folder = next((settings.root / "artifacts" / "development").iterdir())
    assert json.loads((folder / "summary.json").read_text())["images"] == 8
    with (folder / "images.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 8
    assert (folder / "summary.csv").exists() and list(folder.glob("tp_*.png"))


def test_cli_without_display(settings, monkeypatch, capsys):
    monkeypatch.setattr(cli, "configure_logging", lambda *args: None)
    monkeypatch.setattr(cli, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "ScreenCapture", lambda *args: pytest.fail("capture"))
    args = ["--config", str(settings.root / "config.yaml")]
    assert cli.main([*args, "--generate-samples", "3"]) == 0
    capsys.readouterr()
    folder = next((settings.root / "artifacts" / "samples").iterdir())
    assert len(json.loads((folder / "annotations.json").read_text())) == 3
    assert cli.main([*args, "--detect-image", str(folder / "sample_0000.png")]) == 0
    assert json.loads(capsys.readouterr().out)["detected"]
    assert cli.main([*args, "--detect-image", str(folder / "annotations.json")]) == 1
    monkeypatch.setattr(cli, "evaluate", lambda *args, **kw: kw)
    for option, count in [("--benchmark-detection", 30), ("--evaluate-detection", 300)]:
        assert cli.main([*args, option]) == 0
        assert json.loads(capsys.readouterr().out)["positives"] == count
