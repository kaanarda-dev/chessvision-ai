"""Exercise the complete CLI and loader on disposable legal Phase 4 data."""

import shutil

import cv2
import numpy as np
import pytest

from chessvision import cli
from chessvision.augmentation import cli as augment_cli
from chessvision.augmentation.audit import destination, validate, verified
from chessvision.augmentation.loader import Dataset
from chessvision.augmentation.presets import preset
from chessvision.augmentation.preview import Viewer, gallery, inspect
from chessvision.augmentation.review import classify, compare
from chessvision.augmentation.statistics import benchmark, evaluate
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.dataset_builder import build
from chessvision.dataset.models import Plan
from chessvision.dataset.quality_control import audit


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    base = tmp_path_factory.mktemp("fixtures")
    plan = Plan(
        seed=120,
        protocol="style",
        resolutions=(512,),
        quotas={c.name: 4 for c in CLASSES},
    )
    root = build(base, plan)
    assert audit(root)["training_ready"]
    return root


@pytest.fixture
def copy(original, tmp_path):
    return shutil.copytree(original, tmp_path / original.name), tmp_path / "output"


def test_verify_read_only_and_batches(copy):
    root, out = copy
    old = root / "reports/quality_report.json"
    io.write(
        old,
        dict(io.read(old), training_ready=False, status="Manual review: revalidate"),
    )
    io.write(root / "reports/flags.json", [])
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    train = Dataset(root, output=out)
    info = verified(root, out)
    assert info["verified"] and not info["previous_ready"]
    expected = np.stack([train.load(i) for i in range(len(train))]) / 255.0
    np.testing.assert_allclose(info["mean"], expected.mean(axis=(0, 1, 2)))
    np.testing.assert_allclose(info["std"], expected.std(axis=(0, 1, 2)))
    assert len(train) == 26
    one, y = train[0]
    assert one.shape == (3, 64, 64) and isinstance(y, np.int64)
    x, labels = next(train.batches(16, epoch=2))
    assert x.shape == (16, 3, 64, 64) and labels.shape == (16,)
    assert labels.dtype == np.int64
    assert labels.tolist() == [train.rows[i]["class_id"] for i in train.order(2)[:16]]
    np.testing.assert_array_equal(x, next(train.batches(16, epoch=2))[0])
    assert not np.array_equal(train.order(1), train.order(2))
    assert len(list(train.batches(16, drop_last=True))) == 1
    assert list(train.batches(16, layout="HWC"))[-1][0].shape == (10, 64, 64, 3)
    for split in ("validation", "test"):
        data = Dataset(root, split, output=out, config=preset("strong"))
        for i in data.order():
            image = data.load(i)
            assert data.transform(i, image).status == "protected"
            np.testing.assert_array_equal(
                data.norm.inverse(data.item(i, 3, 2)[0]), image
            )
            assert (data.rows[i]["style"] == "seal") == (split == "test")
        for func in (Viewer, gallery, benchmark):
            with pytest.raises(ValueError):
                func(data)
        with pytest.raises(ValueError):
            evaluate(data, [preset()])
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    with pytest.raises(ValueError):
        next(train.batches(0))
    with pytest.raises(ValueError):
        Dataset(root, "real", output=out)
    with pytest.raises(ValueError):
        benchmark(train, sizes=(0,))


def test_stale_or_corrupt(copy):
    root, out = copy
    with pytest.raises(ValueError):
        destination(root, root / "test/preview")
    train = Dataset(root, output=out)
    image = train.load(0)
    row = train.rows[0]
    io.save_image(root / row["path"], 255 - image)
    with pytest.raises(ValueError, match="RGB"):
        train.load(0)
    row["split"] = "validation"
    with pytest.raises(ValueError):
        train.load(0)
    with pytest.raises(ValueError):
        train.transform(0, image)
    with pytest.raises(ValueError, match="Verification failed"):
        validate(root, out)
    with pytest.raises(ValueError, match="stale"):
        verified(root, out)
    io.write(root / "reports/flags.json", ["suspicious"])
    with pytest.raises(ValueError, match="flags"):
        Dataset(root, output=out)


def test_detect_report_mismatch(copy):
    root, out = copy
    p = root / "reports/summary.json"
    summary = io.read(p)
    summary["training_rgb_mean"][0] += 0.1
    io.write(p, summary)
    with pytest.raises(ValueError, match="Statistics"):
        validate(root, out)
    p = root / "reports/quality_report.json"
    io.write(p, dict(io.read(p), training_ready=False))
    with pytest.raises(ValueError, match="integrity"):
        validate(root, out)


def test_cli_and_gallery(copy, monkeypatch):
    root, out = copy

    def run(action, *extra):
        return cli.main(
            ["augment", action, "--path", str(root), "--output", str(out), *extra]
        )

    assert run("validate") == 0
    assert run("compare") == 0
    assert run("gallery") == 0
    assert len(list((out / "gallery").glob("*.png"))) == 14
    assert run("evaluate", "--samples", "4", "--views", "2") == 0
    report = io.read(out / "evaluation.json")
    assert sum(r["images"] for r in report["groups"] if r["group"] == "all") == 40
    assert run("benchmark", "--samples", "4", "--batch-size", "2") == 0
    assert io.read(out / "benchmark.json")["rows"][0]["batches"] == 2
    assert run("preview", "--epoch", "-1") == 1
    monkeypatch.setattr(augment_cli, "inspect", lambda *args: None)
    assert run("preview", "--preset", "STRONG") == 0

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(augment_cli, "inspect", stop)
    assert run("preview") == 130


def test_inspector_and_pair_review(copy, monkeypatch):
    root, out = copy
    train = Dataset(root, output=out)
    viewer = Viewer(train)
    for key in ["a", "n", " ", "1", "2", "3", "4", "5", "6", "c", "s", "m", "r"]:
        assert viewer.key(key)
        assert viewer.draw().shape == (746, 1120, 3)
    assert not viewer.key("q") and len(list((out / "saved").glob("*.png"))) == 1
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *_: ord("q"))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    inspect(train)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 0)
    inspect(train)
    a = next(row for row in train.rows if row["class_id"])
    b = next(
        r
        for r in Dataset(root, "test", output=out).rows
        if r["class_id"] == a["class_id"]
    )
    left, right = (io.image(root / row["path"]) for row in (a, b))
    assert classify(a, a, left, left)["reason"] == "source_or_duplicate"
    assert classify(a, b, left, right)["reason"] == "unresolved"
    clone = dict(b, style=a["style"], asset=a["asset"])
    assert classify(a, clone, left, right)["same_asset"]
    emp = dict(a, class_id=0, theme="garden")
    assert (
        classify(emp, dict(b, class_id=0, theme="garden"), left, right)["reason"]
        == "flat_or_coordinates"
    )
    # Inject a pair in this disposable output only to exercise a non-empty sheet.
    io.write(
        out / "audit/leakage_report.json",
        dict(near_cross_split=1, review_pairs=[[a["sample_id"], b["sample_id"]]]),
    )
    assert compare(root, out)["reviewed"] == 1
    assert (out / "audit/pairs_01.png").exists()
