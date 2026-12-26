"""Per-layer shapes, parameters, activation memory and operation counts."""

import torch
from torch import nn

CONVENTIONS = (
    "MACs count multiply-add pairs in convolution and linear layers only.",
    "FLOPs = 2 x MACs. BatchNorm, ReLU, pooling and bias additions are excluded.",
    "Activation memory sums float32 leaf outputs. Real peak memory differs.",
)


def _pair(value):
    return list(value) if isinstance(value, tuple) else [value, value]


def _macs(module, output):
    if isinstance(module, nn.Conv2d):
        k = module.kernel_size[0] * module.kernel_size[1]
        return output[0].numel() * k * module.in_channels // module.groups
    if isinstance(module, nn.Linear):
        return module.in_features * module.out_features
    return 0


def summarize(model: nn.Module, batch_size: int = 1) -> dict:
    """Trace one zero batch in evaluation mode, then remove every hook."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Positive batch size required")
    layers, handles = [], []

    def record(name):
        def hook(module, inputs, output):
            own = list(module.parameters(recurse=False))
            spatial = hasattr(module, "kernel_size")
            layers.append(
                dict(
                    name=name,
                    type=type(module).__name__,
                    input=list(inputs[0].shape),
                    output=list(output.shape),
                    kernel=_pair(module.kernel_size) if spatial else None,
                    stride=_pair(module.stride) if spatial else None,
                    padding=_pair(module.padding) if spatial else None,
                    parameters=sum(p.numel() for p in own),
                    trainable=sum(p.numel() for p in own if p.requires_grad),
                    activation_bytes=output.numel() * output.element_size(),
                    macs=_macs(module, output),
                )
            )

        return hook

    training = model.training
    first = next(model.parameters())
    cfg = model.config
    try:
        for name, module in model.named_modules():
            if not list(module.children()):
                handles.append(module.register_forward_hook(record(name)))
        model.eval()
        with torch.inference_mode():
            model(
                torch.zeros(
                    batch_size,
                    cfg.input_channels,
                    cfg.input_size,
                    cfg.input_size,
                    device=first.device,
                )
            )
    finally:
        for handle in handles:
            handle.remove()
        model.train(training)
    state = model.state_dict().values()
    macs = sum(r["macs"] for r in layers)
    return dict(
        model=cfg.name,
        batch_size=batch_size,
        layers=layers,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        buffers=sum(b.numel() for b in model.buffers()),
        parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        state_bytes=sum(t.numel() * t.element_size() for t in state),
        activation_bytes=sum(r["activation_bytes"] for r in layers),
        macs_per_image=macs,
        flops_per_image=2 * macs,
        conventions=list(CONVENTIONS),
    )


def expected_parameters(config) -> int:
    """Closed-form count, independent from the module implementation."""
    total, inputs = 0, config.input_channels
    for outputs in config.channels:
        total += 9 * inputs * outputs + 9 * outputs * outputs  # two convolutions
        total += 2 * (2 * outputs)  # scale and offset in two BatchNorm layers
        inputs = outputs
    return total + (inputs + 1) * config.classes


def format_summary(info: dict) -> str:
    def dims(values):
        return "x".join(map(str, values)) if values else "-"

    head = (
        f"{'Layer':<16}{'Type':<19}{'Input':<16}{'Output':<16}"
        f"{'K':<5}{'S':<5}{'P':<5}{'Params':>9}{'Train':>9}{'Act KiB':>10}{'MACs':>13}"
    )
    lines = [f"{info['model']}  batch={info['batch_size']}", head, "-" * len(head)]
    for r in info["layers"]:
        lines.append(
            f"{r['name']:<16}{r['type']:<19}{dims(r['input']):<16}"
            f"{dims(r['output']):<16}{dims(r['kernel']):<5}{dims(r['stride']):<5}"
            f"{dims(r['padding']):<5}{r['parameters']:>9,}{r['trainable']:>9,}"
            f"{r['activation_bytes'] / 1024:>10,.1f}{r['macs']:>13,}"
        )
    lines += [
        "-" * len(head),
        f"Parameters        {info['parameters']:,} ({info['trainable']:,} trainable)",
        f"Parameter memory  {info['parameter_bytes'] / 2**20:.3f} MiB",
        f"Saved state       {info['state_bytes'] / 2**20:.3f} MiB",
        f"Activations       {info['activation_bytes'] / 2**20:.3f} MiB",
        f"MACs / FLOPs      {info['macs_per_image'] / 1e6:.2f} M / "
        f"{info['flops_per_image'] / 1e6:.2f} M per image",
        *info["conventions"],
    ]
    return "\n".join(lines)
