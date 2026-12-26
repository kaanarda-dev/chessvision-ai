"""Architecture, initialization, summary, device and checkpoint contracts."""

import logging
from dataclasses import replace

import pytest
import torch
from torch import nn

from chessvision.dataset.classes import CLASSES
from chessvision.ml.core import device as devices
from chessvision.ml.core.checkpoints import load_checkpoint, save_checkpoint
from chessvision.ml.core.configuration import (
    MLConfig,
    ModelConfig,
    load_ml_config,
)
from chessvision.ml.core.reproducibility import (
    experiment,
    random_state,
    restore_random_state,
)
from chessvision.ml.diagnostics.architecture import forward_test
from chessvision.ml.diagnostics.benchmark import benchmark_model
from chessvision.ml.diagnostics.visualization import capture
from chessvision.ml.models.chessvision_net import predict_probabilities
from chessvision.ml.models.registry import build_model
from chessvision.ml.models.summary import (
    expected_parameters,
    format_summary,
    summarize,
)

SMALL = ModelConfig(channels=(4, 6, 8, 10))
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")


@pytest.fixture
def batch():
    return torch.randn(4, 3, 64, 64, generator=torch.Generator().manual_seed(1))


def test_shapes_and_contract(batch):
    model = build_model().eval()
    with capture(model) as found:
        out = model(batch)
    assert out.shape == (4, len(CLASSES)) and out.dtype == torch.float32
    expected = dict(
        block1=(32, 32, 32), block2=(64, 16, 16), block3=(128, 8, 8), block4=(256, 8, 8)
    )
    assert {k: tuple(found[k].shape[1:]) for k in expected} == expected
    assert found["pool"].shape == (4, 256, 1, 1)
    assert found["block1.relu2"].shape == (4, 32, 64, 64)
    assert not any(m._forward_hooks for m in model.modules())
    for bad in (batch[0], batch[:, :1], batch[..., :32], batch.to(torch.uint8)):
        with pytest.raises(ValueError):
            model(bad)


def test_layer_order_and_options():
    model = build_model()
    kinds = [type(m).__name__ for m in model.block1.children()]
    assert kinds == ["Conv2d", "BatchNorm2d", "ReLU"] * 2 + ["MaxPool2d"]
    assert model.block4.pool is None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            assert module.bias is None and module.kernel_size == (3, 3)
            assert module.padding == module.stride == (1, 1)
    assert model.dropout.p == 0.25
    assert not any(isinstance(m, nn.Softmax) for m in model.modules())


def test_parameter_counts_and_macs():
    model = build_model()
    info = summarize(model, 2)
    # Written out by hand: convolutions, BatchNorm pairs, linear layer.
    convolutions = 864 + 9216 + 18432 + 36864 + 73728 + 147456 + 294912 + 589824
    total = convolutions + 1920 + 3341
    assert info["parameters"] == info["trainable"] == total == 1_176_557
    assert expected_parameters(model.config) == total
    assert expected_parameters(SMALL) == summarize(build_model(SMALL))["parameters"]
    macs = 4096 * 10080 + 1024 * 55296 + 256 * 221184 + 64 * 884736 + 256 * 13
    assert info["macs_per_image"] == macs and info["flops_per_image"] == 2 * macs
    for size in (1, 3):
        assert summarize(model, size)["macs_per_image"] == macs
    first = info["layers"][0]
    assert first["name"] == "block1.conv1" and first["output"] == [2, 32, 64, 64]
    assert first["activation_bytes"] == 2 * 32 * 64 * 64 * 4
    assert "1,176,557" in format_summary(info)
    assert model.training and not any(m._forward_hooks for m in model.modules())
    model.block1.requires_grad_(False)
    assert summarize(model)["trainable"] == total - 864 - 9216 - 128
    with pytest.raises(ValueError):
        summarize(model, 0)


def test_initialization():
    state = torch.get_rng_state()
    a, b, c = build_model(seed=5), build_model(seed=5), build_model(seed=6)
    assert torch.equal(state, torch.get_rng_state())
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(x, y) and torch.isfinite(x).all()
    assert not torch.equal(a.block1.conv1.weight, c.block1.conv1.weight)
    assert not torch.equal(a.classifier.weight, c.classifier.weight)
    weight = a.block4.conv2.weight
    assert weight.std().item() == pytest.approx((2 / (256 * 9)) ** 0.5, rel=0.02)
    assert (a.block1.bn1.weight == 1).all() and (a.block1.bn1.bias == 0).all()
    assert a.classifier.weight.std().item() == pytest.approx(0.01, rel=0.1)
    assert (a.classifier.bias == 0).all()
    with pytest.raises(ValueError, match="Unknown model"):
        build_model(ModelConfig(name="Other"))


def test_probabilities_and_modes(batch):
    model = build_model()
    p = predict_probabilities(model, batch)
    assert model.training
    torch.testing.assert_close(p.sum(1), torch.ones(4))
    assert torch.equal(p, predict_probabilities(model, batch))
    before = model.block1.bn1.running_mean.clone()
    model.eval()
    model(batch)
    assert torch.equal(before, model.block1.bn1.running_mean)
    model.train()
    first, second = model(batch), model(batch)
    assert not torch.equal(first, second)  # dropout masks differ
    assert not torch.equal(before, model.block1.bn1.running_mean)


def test_cross_entropy_expects_logits():
    logits = torch.tensor([[2.0, 0.0, -1.0]])
    loss = nn.functional.cross_entropy(logits, torch.tensor([0]))
    exp = logits.exp()
    torch.testing.assert_close(loss, -(exp[0, 0] / exp.sum()).log())


def test_forward_validation(batch):
    cfg = MLConfig(model=SMALL)
    report = forward_test(cfg, "cpu", batch, sizes=(1, 8))
    assert report["passed"]
    assert [r["status"] for r in report["rows"]] == [
        "pass",
        "pass",
        "pass",
        "too few images",
    ]


def test_configuration(tmp_path, monkeypatch):
    path = tmp_path / "ml.yaml"
    path.write_text("data: {batch_size: 16, augmentation: none}", "utf8")
    cfg = load_ml_config(path)
    assert cfg.data.batch_size == 16 and cfg.model.channels == (32, 64, 128, 256)
    assert MLConfig.from_mapping(cfg.to_dict()) == cfg
    for text in (
        "[]",
        "other: {}",
        "model: 3",
        "model: {depth: 3}",
        "model: {classes: 12}",
        "model: {channels: [1, 2]}",
        "model: {channels: [1, 2, 3, 0]}",
        "model: {dropout: 1}",
        "device: {target: tpu}",
        "device: {mixed_precision: 1}",
        "data: {batch_size: 0}",
        "data: {batch_size: true}",
        "data: {pin_memory: sometimes}",
        "data: {augmentation: wild}",
        "experiment: {seed: -1}",
        "model: [",
    ):
        path.write_text(text, "utf8")
        with pytest.raises(ValueError):
            load_ml_config(path)
    with pytest.raises(ValueError, match="Cannot load"):
        load_ml_config(tmp_path / "missing.yaml")
    monkeypatch.chdir(tmp_path)
    path.unlink()
    assert load_ml_config() == MLConfig()


def test_project_configuration_matches_defaults(pytestconfig):
    assert load_ml_config(pytestconfig.rootpath / "ml.yaml") == MLConfig()


def test_device_fallback(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    logger = logging.getLogger("chessvision.ml")
    monkeypatch.setattr(logging.getLogger("chessvision"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        chosen = devices.select_device("auto")
    assert chosen.device.type == "cpu" and "fallback" in chosen.reason
    assert "Falling back" in caplog.text
    assert devices.select_device("cpu").reason == "CPU requested"
    with pytest.raises(ValueError, match="unavailable"):
        devices.select_device("cuda")
    with pytest.raises(ValueError):
        devices.select_device("tpu")
    assert not devices.environment()["cuda_available"]


def test_failed_cuda_computation_is_reported(monkeypatch):
    def fail(*_):
        raise RuntimeError("driver")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "cuda", fail)
    check = devices.verify_cuda(4)
    assert not check["ok"] and "driver" in check["reason"]
    assert devices.select_device("auto").device.type == "cpu"


def test_experiment_scope():
    state = torch.get_rng_state()
    with experiment(3):
        a = torch.rand(2)
        assert torch.are_deterministic_algorithms_enabled()
    with experiment(3):
        assert torch.equal(a, torch.rand(2))
    assert torch.equal(state, torch.get_rng_state())
    assert not torch.are_deterministic_algorithms_enabled()
    with pytest.raises(ValueError):
        with experiment(-1):
            pass
    saved = random_state()
    a = torch.rand(2)
    restore_random_state(saved)
    assert torch.equal(a, torch.rand(2))


DATA = dict(
    dataset=dict(version="v", fingerprint="f"),
    normalization=dict(mean=[0.5] * 3, std=[0.2] * 3),
)


def test_checkpoint_round_trip(tmp_path, batch):
    cfg = MLConfig(model=SMALL)
    model = build_model(SMALL, 9)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    nn.functional.cross_entropy(model(batch), torch.arange(4)).backward()
    optimizer.step()
    scheduler.step()
    path = save_checkpoint(
        tmp_path / "a/model.pt",
        model,
        cfg,
        kind="trained",
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        metrics=dict(loss=2.0),
        include_random_state=True,
        **DATA,
    )
    assert [p.name for p in path.parent.iterdir()] == ["model.pt"]
    loaded = load_checkpoint(path, kind="trained", **DATA)
    assert not loaded.model.training and loaded.config == cfg
    assert torch.equal(
        predict_probabilities(model, batch), predict_probabilities(loaded.model, batch)
    )
    assert loaded.data["epoch"] == 1 and loaded.data["scheduler"]
    fresh = torch.optim.AdamW(loaded.model.parameters())
    fresh.load_state_dict(loaded.data["optimizer"])
    restore_random_state(loaded.data["random_state"])


def test_checkpoint_rejections(tmp_path):
    cfg = MLConfig(model=SMALL)
    model = build_model(SMALL)
    path = tmp_path / "m.pt"
    options = dict(kind="diagnostic", **DATA)
    with pytest.raises(ValueError, match="kind"):
        save_checkpoint(path, model, cfg, kind="best", **DATA)
    with pytest.raises(ValueError, match="epoch"):
        save_checkpoint(path, model, cfg, kind="trained", **DATA)
    with pytest.raises(ValueError, match="differ"):
        save_checkpoint(path, model, MLConfig(), **options)
    save_checkpoint(path, model, cfg, **options)
    for expected in (
        dict(kind="trained"),
        dict(dataset=dict(version="w")),
        dict(normalization=dict(mean=[0])),
    ):
        with pytest.raises(ValueError):
            load_checkpoint(path, **expected)
    original = torch.load(path, weights_only=True)

    def broken(**changes):
        torch.save({**original, **changes}, path)
        with pytest.raises(ValueError) as error:
            load_checkpoint(path)
        return str(error.value)

    classes = dict(original["classes"])
    classes["classes"] = classes["classes"][::-1]
    assert "class mapping" in broken(classes=classes)
    assert "version" in broken(architecture_version=2)
    assert "name" in broken(architecture="Other")
    assert "format" in broken(format=0)
    config = replace(cfg, model=replace(SMALL, channels=(4, 6, 8, 12))).to_dict()
    assert "fit" in broken(config=config)
    torch.save(dict(original, metrics=ModelConfig()), path)  # arbitrary object
    with pytest.raises(ValueError, match="unsafe"):
        load_checkpoint(path)
    with pytest.raises(OSError):
        load_checkpoint(tmp_path / "none.pt")


def test_failed_save_keeps_previous_file(tmp_path, monkeypatch):
    cfg = MLConfig(model=SMALL)
    model = build_model(SMALL)
    path = save_checkpoint(tmp_path / "m.pt", model, cfg, kind="diagnostic", **DATA)
    before = path.read_bytes()

    def fail(_, stream):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        save_checkpoint(path, model, cfg, kind="diagnostic", **DATA)
    assert path.read_bytes() == before and len(list(tmp_path.iterdir())) == 1


@gpu
@pytest.mark.gpu
def test_gpu_matches_cpu(tmp_path, batch):
    check = devices.verify_cuda()
    assert check["ok"], check
    before = torch.backends.cudnn.allow_tf32
    with devices.full_float32():
        assert not torch.backends.cudnn.allow_tf32
    assert torch.backends.cudnn.allow_tf32 == before
    assert devices.select_device("cuda").device.type == "cuda"
    assert forward_test(MLConfig(), "cuda", batch, sizes=(1, 4))["passed"]
    small = MLConfig(model=SMALL)
    for amp in (False, True):
        row = benchmark_model(small, "cuda", (2,), amp=amp, budget=0)["rows"][0]
        assert row["finite"] and row["train_peak_mib"] > 0
    cfg = MLConfig()
    model = build_model().cuda()
    path = save_checkpoint(tmp_path / "g.pt", model, cfg, kind="diagnostic", **DATA)
    cpu = load_checkpoint(path).model
    cuda = load_checkpoint(path, "cuda").model
    expected = predict_probabilities(model, batch.cuda())
    assert torch.equal(expected, predict_probabilities(cuda, batch.cuda()))
    actual = predict_probabilities(cpu, batch)
    torch.testing.assert_close(actual, expected.cpu(), atol=1e-4, rtol=0)
