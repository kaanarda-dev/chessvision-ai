"""Numeric, semantic guard and determinism checks on known RGB fixtures."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from chessvision.augmentation import pipeline
from chessvision.augmentation.degradation import degrade
from chessvision.augmentation.geometric import warp
from chessvision.augmentation.loader import Normalizer
from chessvision.augmentation.models import DEGRADE, OPS, Config
from chessvision.augmentation.photometric import adjust, highlight
from chessvision.augmentation.pipeline import augment
from chessvision.augmentation.presets import PRESETS, preset
from chessvision.augmentation.reproducibility import derive
from chessvision.augmentation.validation import reason


def fixture():
    rgb = np.full((64, 64, 3), [80, 114, 30], np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    cv2.circle(mask, (28, 31), 14, 255, -1)
    rgb[mask > 0] = [220, 221, 215]
    return rgb, mask


def force(*keys):
    return Config(unchanged=0, degrees=3, limit=5, probabilities=dict.fromkeys(keys, 1))


@pytest.mark.parametrize("op", OPS)
def test_all_operations(op):
    image, mask = fixture()
    orig = image.copy()
    cfg = force(op)
    results = [
        augment(
            image, 2, "example", "train", version="v", epoch=n, mask=mask, config=cfg
        )
        for n in range(6)
    ]
    assert all(
        r.class_id == 2
        and r.valid
        and r.image.dtype == np.uint8
        and r.image.shape == image.shape
        and not np.shares_memory(r.image, image)
        for r in results
    )
    assert any(op in r.operations and r.status == "augmented" for r in results)
    np.testing.assert_array_equal(orig, image)


@pytest.mark.parametrize(
    "split,kw",
    [
        ("validation", {}),
        ("test", {}),
        ("held_out", {}),
        ("real", {}),
        ("train", {"real": True}),
        ("train", {"held_out": True}),
    ],
)
def test_protected(split, kw, monkeypatch):
    x, _ = fixture()
    monkeypatch.setattr(
        pipeline, "compose", lambda *_: pytest.fail("training RNG used")
    )
    result = augment(x, 4, "x", split, version="v", config=preset("strong"), **kw)
    assert not result.operations and result.status == "protected"
    np.testing.assert_array_equal(x, result.image)


def test_photometric_math():
    x = np.array([[[200, 100, 50], [255, 255, 255]]], np.uint8)
    np.testing.assert_array_equal(
        adjust(x, "brightness", 1.15)[0], [[230, 115, 58], [255] * 3]
    )
    np.testing.assert_allclose(
        adjust(x, "gamma", 0.9), 255 * (x / 255) ** 0.9, atol=0.51
    )
    assert adjust(x, "contrast", 0.86).std() < x.std()
    assert adjust(x, "saturation", 0.85)[0, 0, 2] > 50
    assert adjust(x, "hue", 2)[0, 0, 0] == 200
    with pytest.raises(ValueError):
        adjust(x, "inverse", 1)


def test_geometry_and_estimated_background():
    rgb, mask = fixture()
    out, moved, retention = warp(rgb, mask, 2, -1)
    np.testing.assert_array_equal(moved[:-1, 2:], mask[1:, :-2])
    np.testing.assert_array_equal(out[0, 0], rgb[0, 0])
    assert retention == 1
    assert warp(rgb, mask, scale=1.05)[1].sum() > mask.sum()
    assert warp(rgb, None, 1, 0)[2] is None
    bg = highlight(rgb, mask, (255, 243, 45), 0.2)
    np.testing.assert_array_equal(bg[mask > 0], rgb[mask > 0])
    assert not np.array_equal(bg, rgb)
    result = augment(rgb, 2, "a", "train", config=force("highlight"), version="v")
    assert result.skipped and not result.operations


def test_codec_and_noise():
    rng = np.random.default_rng(10)
    red = np.full((64, 64, 3), [222, 36, 18], np.uint8)
    np.testing.assert_allclose(degrade(red, "jpeg", 75, rng), red, atol=4)
    x, _ = fixture()
    assert degrade(x, "blur", 0.95, rng).std() < x.std()
    noisy = degrade(red, "noise", 3, rng).astype(float) - red
    assert abs(noisy.mean()) < 0.12 and 2.8 < noisy.std() < 3.2
    with pytest.raises(ValueError):
        degrade(x, "bad", 1, rng)


def test_same_view_is_worker_order_independent():
    x, _ = fixture()

    def apply(**kwargs):
        return augment(
            x, 6, "id", "train", config=force("noise"), version="v", **kwargs
        )

    first = apply()
    for other in [apply(seed=43), apply(epoch=1), apply(view=1)]:
        assert other.seed != first.seed and not np.array_equal(other.image, first.image)
    np.testing.assert_array_equal(first.image, apply().image)
    assert first.operations == apply().operations
    assert len({derive(42, v, s, 0) for v in ("v", "v2") for s in ("a", "b")}) == 4
    for cfg in PRESETS.values():
        assert preset(cfg.name, Path("augmentation.yaml")).name == cfg.name
        r = augment(x, 6, "id", "train", config=cfg, version="v")
        assert len(r.operations) <= cfg.limit
        assert len(set(DEGRADE).intersection(r.operations)) <= cfg.max_degradations
    assert (
        augment(x, 6, "id", "train", config=preset("none"), version="v").status
        == "unchanged"
    )


def test_empty_blank_and_quality_guards(monkeypatch):
    x, mask = fixture()
    flat = np.full_like(x, 100)
    assert reason(flat, flat, 0, None, None) is None
    assert reason(x, flat, 2, None, None).startswith("blank")
    assert reason(x, np.zeros_like(x), 2, None, None) == "clipping"
    assert reason(x, x, 2, mask, 0.91) == "foreground loss"
    assert reason(x, x, 10, mask, 1) == "piece tone"
    assert reason(x, x, 2, np.zeros_like(mask), 1) == "missing foreground"
    assert reason(x, cv2.GaussianBlur(x, (13, 13), 3), 2, None, None) == "blur"
    mask[0] = 255
    assert reason(x, x, 2, mask, 1) == "foreground at edge"
    monkeypatch.setattr(pipeline, "compose", lambda *_: (flat, {}, None, None, ()))
    r = augment(x, 2, "a", "train", version="v", config=force("brightness"))
    assert r.status == "fallback" and len(r.rejected) == 3 and r.valid
    np.testing.assert_array_equal(x, r.image)
    monkeypatch.setattr(
        pipeline, "compose", lambda *_: (x.astype(float), {}, None, None, ())
    )
    assert (
        augment(x, 2, "a", "train", version="v", config=force("gamma")).status
        == "fallback"
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(name="other"),
        dict(limit=9),
        dict(degrees=4),
        dict(noise=-1),
        dict(min_quality=40),
        dict(min_size=0),
        dict(shift=1.1),
        dict(unchanged=float("nan")),
        dict(probabilities={"flip": 0.1}),
        dict(probabilities={"brightness": 1.1}),
        dict(retries=8),
    ],
)
def test_bad_config(bad):
    with pytest.raises(ValueError):
        replace(Config(), **bad)


def test_bad_input(tmp_path):
    x, _ = fixture()
    for invalid in (x.astype(np.float32), x[:50], x[:, :, 0], None):
        with pytest.raises(ValueError):
            augment(invalid, 2, "x", "train", version="v")
    for cid, split, kw in [
        (13, "train", {}),
        ("1", "train", {}),
        (1, "unknown", {}),
        (1, "train", dict(epoch=-1)),
        (1, "train", dict(mask=x[:, :, 0] * 0)),
    ]:
        with pytest.raises(ValueError):
            augment(x, cid, "x", split, version="v", **kw)
    with pytest.raises(ValueError):
        augment(np.zeros_like(x), 2, "x", "train", version="v")
    path = tmp_path / "bad.yaml"
    for s in ("wrong: {}", "standard: {name: light}"):
        path.write_text("augmentation:\n  " + s)
        with pytest.raises(ValueError):
            preset("standard", path)


def test_normalization_round_trip_and_double_guard():
    x, _ = fixture()
    norm = Normalizer([0.4, 0.5, 0.6], [0.22, 0.33, 0.44])
    y = norm.apply(x)
    assert y.dtype == np.float32 and y.shape == (3, 64, 64) and y.flags.c_contiguous
    np.testing.assert_allclose(
        y[:, 0, 0], (x[0, 0] / 255 - [0.4, 0.5, 0.6]) / [0.22, 0.33, 0.44], atol=1e-6
    )
    for layout in ("CHW", "HWC"):
        np.testing.assert_array_equal(norm.inverse(norm.apply(x, layout)), x)
    with pytest.raises(ValueError):
        norm.apply(norm.apply(x, "HWC"))
    with pytest.raises(ValueError):
        norm.apply(x, "bad")
    with pytest.raises(ValueError):
        norm.inverse(x)
    with pytest.raises(ValueError):
        Normalizer([0.3] * 3, [0] * 3)
