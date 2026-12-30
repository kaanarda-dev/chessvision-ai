"""Loading and running the frozen network for live use. Synthetic data only."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_specialist_training import trained, world  # noqa: E402, F401

from chessvision.dataset import manifest as io  # noqa: E402
from chessvision.live import inference_engine as live  # noqa: E402
from chessvision.live.models import Frame, State  # noqa: E402
from chessvision.live.recognizer import Recognizer  # noqa: E402
from chessvision.live.scenes import Painter, Scene  # noqa: E402
from chessvision.ml.specialist import selection  # noqa: E402


@pytest.fixture(scope="module")
def run(world, trained):  # noqa: F811
    folder, _ = trained
    selection.freeze(folder)
    return folder


@pytest.fixture(scope="module")
def engine(run):
    return live.load_engine("specialist", "cpu", root=run.parent)


def test_the_selected_checkpoint_is_loaded(run, engine):
    chosen = selection.read(run)
    row = chosen["checkpoints"][chosen["primary"]]
    assert engine.info["checkpoint"] == chosen["primary"]
    assert engine.info["model_fingerprint"] == row["model_fingerprint"]
    assert engine.info["epoch"] == row["epoch"]
    assert engine.device == "cpu" and engine.gpu_memory_mib() is None
    assert not engine.found.model.training
    assert engine.placement is not None


def test_batch_shapes_and_normalization_once(engine, monkeypatch):
    seen = []
    model = engine.found.model

    class Spy:
        training = False

        def __call__(self, x):
            assert torch.is_inference_mode_enabled()
            seen.append(x.clone())
            return model(x)

    monkeypatch.setattr(engine.found, "model", Spy(), raising=False)
    rng = np.random.default_rng(1)
    squares = rng.integers(0, 256, (64, 64, 64, 3), np.uint8)
    before = squares.copy()
    found = engine.classify(squares)
    assert np.array_equal(squares, before)
    assert [tuple(x.shape) for x in seen] == [(64, 3, 64, 64)]
    mean, std = (np.ravel(v).reshape(1, 3, 1, 1) for v in (engine.mean, engine.std))
    expected = (squares.transpose(0, 3, 1, 2) / 255 - mean) / std
    assert np.allclose(seen[0].numpy(), expected, atol=1e-5)
    assert found.ids.shape == (64,) and found.kind == "softmax"
    assert (found.score >= found.margin).all() and (found.entropy >= 0).all()
    assert (found.ids != found.second).all()
    with pytest.raises(ValueError, match="64 RGB"):
        engine.classify(squares[:8])


def test_live_use_changes_no_file(run, engine):
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    image = Painter.from_artwork().draw(Scene(size=480, canvas=(800, 600)))
    recognizer = Recognizer(engine)
    for i in range(4):
        state = recognizer.process(Frame(image, i, i / 30))
    assert state.box == (120, 60, 480, 480) and state.state in set(State)
    assert state.inferred is False and len(state.squares) == 64
    live.load_engine("specialist", "cpu", root=run.parent).close()
    assert before == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}


def test_changed_checkpoint_is_refused(run):
    name = selection.read(run)["primary"]
    file = run / "runs" / name / "best.pt"
    good = file.read_bytes()
    try:
        file.write_bytes(good + b"x")
        with pytest.raises(ValueError, match="checkpoint file changed"):
            live.load_engine("specialist", "cpu", root=run.parent)
    finally:
        file.write_bytes(good)
    frozen = io.read(run / "selection.json")
    try:
        io.write(run / "selection.json", frozen | dict(primary="scratch_seed9"))
        with pytest.raises(ValueError):
            live.load_engine("specialist", "cpu", root=run.parent)
    finally:
        io.write(run / "selection.json", frozen)


def test_backends_and_cpu_fallback(run, monkeypatch):
    template = live.load_engine("template", root=run.parent)
    assert template.backend == "template" and template.info["templates"] > 13
    assert template.placement is not None
    with pytest.raises(ValueError, match="Unknown backend"):
        live.load_engine("engine", root=run.parent)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    engine = live.load_engine("specialist", "auto", root=run.parent)
    assert engine.device == "cpu" and engine.info["gpu"] == "CPU"
    with pytest.raises((ValueError, RuntimeError)):
        live.load_engine("specialist", "cuda", root=run.parent)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_matches_the_cpu(run, engine):
    gpu = live.load_engine("specialist", "cuda", root=run.parent)
    squares = np.random.default_rng(2).integers(0, 256, (64, 64, 64, 3), np.uint8)
    a, b = engine.classify(squares), gpu.classify(squares)
    assert np.array_equal(a.ids, b.ids) and np.allclose(a.score, b.score, atol=1e-3)
    assert gpu.gpu_memory_mib() > 0
    gpu.close()
