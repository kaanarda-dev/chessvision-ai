"""Deterministic development fixtures independent of the held-out stream."""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from chessvision.core.config import load_config
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.board_tracker import BoardTracker, State
from chessvision.detection.confidence import confidence
from chessvision.detection.models import (
    WEIGHTS,
    DetectionConfig,
    corners,
    iou,
    scale_box,
    translate,
)
from chessvision.detection.synthetic import NEGATIVES, THEMES, Scene, render_scene


@pytest.mark.parametrize(
    "scene",
    [
        Scene(),
        Scene(position=(0, 0), size=640, canvas=(640, 640)),
        Scene(
            canvas=(1920, 1080), position=(1135, 196), size=745, labels=True, ui=True
        ),
        Scene(canvas=(480, 640), position=(260, 325), size=155, border=4),
        Scene(pieces=32, highlights=6, labels=True, ui=True, scale=0.8, noise=2),
        Scene(light=THEMES[5][0], dark=THEMES[5][1], pieces=24, labels=True),
        Scene(
            light=(0, 0, 255), dark=(0, 130, 0), border=2, brightness=5, contrast=0.91
        ),
    ],
)
def test_detection(scene):
    frame = render_scene(scene)
    original = frame.copy()
    result = BoardDetector().detect(frame)
    assert result.detected, result
    assert iou(scene.box, result.bounding_box) > 0.96
    assert result.corners == corners(result.bounding_box)
    assert result.estimated_square_size == pytest.approx(scene.box[2] / 8, abs=0.5)
    assert result.detection_time_ms > 0
    assert result.rejection_reason is None
    assert 1 <= result.candidate_count <= 16
    assert all(0 <= v <= 1 for v in result.diagnostic_scores.values())
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["x"] == result.x and payload["y"] == result.y
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize("kind", NEGATIVES)
def test_negatives(kind):
    result = BoardDetector().detect(render_scene(Scene(kind=kind, seed=16)))
    assert not result.detected and result.rejection_reason
    assert not result.corners and result.estimated_square_size == 0
    assert result.x is None and result.y is None


def test_multiple_and_size_limits():
    frame = render_scene(Scene(canvas=(1200, 640), position=(15, 80), size=480))
    second = render_scene(
        Scene(canvas=(480, 480), position=(0, 0), size=480, pieces=16)
    )
    frame[80:560, 650:1130] = second
    result = BoardDetector().detect(frame)
    assert result.detected and result.candidate_count >= 2
    assert sum(c.reason is None for c in result.candidates) >= 2
    result = BoardDetector(DetectionConfig(max_size=250)).detect(frame)
    assert not result.detected
    assert not BoardDetector().detect(frame[:40]).detected


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros((8, 8, 4), np.uint8),
        np.array([]),
        np.zeros((60, 60, 3), np.float32),
    ],
)
def test_bad_input(bad):
    with pytest.raises(ValueError):
        BoardDetector().detect(bad)


def test_geometry():
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (10, 0, 10, 10)) == 0
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0
    assert translate((50, 60, 400, 400), -1440, -100) == (-1390, -40, 400, 400)
    assert scale_box((50, 60, 400, 400), (800, 600), (400, 300)) == (25, 30, 200, 200)
    scene = Scene()
    detector = BoardDetector()
    frame = render_scene(scene)
    assert detector.detect(frame, search=(50, 30, 600, 600)).bounding_box == scene.box
    with pytest.raises(ValueError):
        detector.detect(frame, cached=(0, 0, 100, 300))
    with pytest.raises(ValueError):
        detector.detect(frame, search=(-1, 0, 500, 500))
    with pytest.raises(ValueError):
        detector.detect(frame, cached=scene.box, search=scene.box)


def test_confidence():
    cfg = DetectionConfig()
    scores = dict.fromkeys(WEIGHTS, 0.75)
    score, reason = confidence(scores, cfg)
    assert score == pytest.approx(0.75) and "acceptance" in reason
    assert confidence(scores, cfg, tracking=True)[1] is None
    assert "rejection" in confidence(scores, replace(cfg, rejection=0.76))[1]
    scores["grid"] = 0.0
    assert "grid" in confidence(scores, cfg)[1]
    scores["grid"] = 1
    weights = {key: float(key == "grid") for key in WEIGHTS}
    assert confidence(scores, replace(cfg, weights=weights)) == (1.0, None)


@pytest.mark.parametrize(
    "override",
    [
        None,
        {"typo": 2},
        {"enabled": 1},
        {"debug": "false"},
        {"interval_ms": 0},
        {"min_size": -1},
        {"max_size": 20},
        {"validation_ms": False},
        {"max_misses": 0},
        {"aspect_tolerance": 0.4},
        {"candidate_limit": 129},
        {"acceptance": 0.4},
        {"weights": {}},
        {"weights": dict.fromkeys(WEIGHTS, 0)},
        {"rejection": float("nan")},
        {"weights": dict(WEIGHTS, grid=-1)},
    ],
)
def test_settings(override, settings):
    path = settings.root / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf8"))
    cfg["detection"] = override
    path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    with pytest.raises(ValueError):
        load_config(path)


def test_tracking():
    tracker = BoardTracker()
    scene = Scene(size=320)
    image = render_scene(scene)
    assert tracker.state == State.SEARCHING
    assert tracker.update(image).bounding_box == scene.box
    assert tracker.state == State.DETECTED
    stable = tracker.update(render_scene(replace(scene, pieces=25, highlights=4)))
    assert stable.bounding_box == scene.box and tracker.state == State.TRACKING
    moved = replace(scene, position=(120, 80), size=360)
    result = tracker.update(render_scene(moved))
    assert result.bounding_box == moved.box and result.detection_method.startswith(
        "local"
    )
    blank = np.zeros_like(image)
    assert not tracker.update(blank).detected and tracker.state == State.LOST
    assert not tracker.update(blank).detected and tracker.box is None
    assert not tracker.update(blank).detected and tracker.state == State.SEARCHING
    tracker.update(image)
    far = replace(scene, position=(600, 300))
    assert not tracker.update(render_scene(far)).detected
    assert tracker.update(render_scene(far)).bounding_box == far.box
    tracker.reset()
    assert tracker.box is None and tracker.state == State.SEARCHING
