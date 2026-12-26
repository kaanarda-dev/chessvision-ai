"""File integrity, isolated staging and deterministic headless measurements."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from chessvision import __version__, cli
from chessvision.detection.synthetic import Scene, render_scene
from chessvision.grid import GridConfig, GridExtractor, exporter
from chessvision.grid_evaluation import benchmark_grid, evaluate_grid, sensitivity


def read(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def test_export(tmp_path):
    image = render_scene(Scene(size=497))
    cfg = GridConfig(orientation="black")
    grid = GridExtractor(cfg).extract(
        image,
        (100, 60, 497, 497),
        screen_origin=(-100, 30),
        frame_id="source-2",
        confidence=0.95,
    )
    a = exporter.export_grid(grid, tmp_path)
    b = exporter.export_grid(grid, tmp_path)
    assert a != b and len(list(a.rglob("*.png"))) == 129
    meta = json.loads((a / "metadata.json").read_text())
    assert meta["frame_id"] == "source-2" and meta["orientation"] == "BLACK_BOTTOM"
    assert (
        meta["detector_confidence"] == 0.95
        and meta["application_version"] == __version__
    )
    assert meta["width"] == meta["height"] == 497 and meta["x_edges"][-1] == 497
    assert meta["preprocessing"]["inner_margin_px"] == 0
    assert len(meta["squares"]) == 64
    np.testing.assert_array_equal(read(a / "board.png"), image[60:557, 100:597])
    for item, square in zip(meta["squares"], grid.squares, strict=True):
        filename = square.algebraic + ".png"
        assert "piece" not in item and "label" not in item
        assert tuple(item["screen_box"]) == square.screen_box
        assert item["mean_bgr"] == pytest.approx(square.statistics["mean_bgr"])
        np.testing.assert_array_equal(read(a / "squares" / filename), square.image)
        assert read(a / "normalized" / filename).shape == (64, 64, 3)
    small = GridExtractor(replace(cfg, export_standardized=False)).extract(grid.board)
    folder = exporter.export_grid(small, tmp_path)
    assert len(list((folder / "squares").iterdir())) == 64
    assert not (folder / "normalized").exists()


def test_failure_cleanup(tmp_path, monkeypatch):
    grid = GridExtractor().extract(render_scene(Scene()))
    encode = cv2.imencode
    attempts = []

    def fail(*args):
        attempts.append(True)
        return encode(*args) if len(attempts) < 6 else (False, None)

    monkeypatch.setattr(cv2, "imencode", fail)
    with pytest.raises(OSError):
        exporter.export_grid(grid, tmp_path)
    assert not list(tmp_path.iterdir())


def test_grid_evaluation(settings):
    report = evaluate_grid(settings.root, settings.grid, settings.detection, count=3)
    assert report["detected"] >= 1 and report["reconstruction_error_pixels"] == 0
    assert report["squares"] == report["detected"] * 64
    assert (Path(report["folder"]) / "boards.csv").exists()
    measurements = benchmark_grid(settings.grid, repeats=2)
    assert measurements["runs"] == 12
    for metric in ("geometry", "extraction", "preprocessing"):
        assert measurements[metric]["mean_ms"] > 0
        assert measurements[metric]["p95_ms"] > 0
    for case in sensitivity():
        if case["side"] == 800:
            dx, dy = case["dx"], case["dy"]
            overlap = (100 - dx) * (100 - dy)
            assert case["mean_iou"] == pytest.approx(overlap / (20000 - overlap))
            assert case["max_boundary_px"] == dx


def test_cli(settings, monkeypatch, capsys):
    monkeypatch.setattr(cli, "configure_logging", lambda *args: None)
    monkeypatch.setattr(cli, "enable_dpi_awareness", lambda: None)
    args = ["--config", str(settings.root / "config.yaml")]
    path = settings.root / "örnek.png"
    path.write_bytes(cv2.imencode(".png", render_scene(Scene()))[1])
    assert cli.main([*args, "--extract-grid", str(path), "--orientation", "black"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["width"] == 512 and info["squares"][0]["algebraic"] == "h1"
    assert cli.main([*args, "--export-squares", str(path)]) == 0
    assert (Path(capsys.readouterr().out.strip()) / "squares" / "a8.png").exists()
    path.write_bytes(cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1])
    assert cli.main([*args, "--extract-grid", str(path)]) == 1
    assert cli.main([*args, "--board-only"]) == 1
    assert cli.main([*args, "--extract-grid", str(path), "--board-only"]) == 0
    assert json.loads(capsys.readouterr().out)["detector_confidence"] is None
    monkeypatch.setattr(cli, "benchmark_grid", lambda *args: {"test": 1})
    monkeypatch.setattr(cli, "evaluate_grid", lambda *args: {"test": 1})
    assert cli.main([*args, "--benchmark-grid"]) == 0
    assert cli.main([*args, "--evaluate-grid"]) == 0
