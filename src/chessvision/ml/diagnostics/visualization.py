"""Educational drawings. Weight origin is printed on every activation image."""

from contextlib import contextmanager

import cv2
import numpy as np
import torch

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.statistics import panel
from chessvision.visualization.render import MINT, MUTED, PANEL, WHITE, label

RANDOM = "RANDOM INITIAL WEIGHTS / NOT LEARNED"
SANITY = "TEMPORARY SANITY WEIGHTS / TINY TRAINING SUBSET ONLY"
BLOCKS = ("block1", "block2", "block3", "block4")
STAGES = tuple(f"{b}.relu2" for b in BLOCKS) + BLOCKS + ("pool",)


@contextmanager
def capture(model, names=STAGES):
    """Collect detached CPU outputs. Hooks are removed even after an error."""
    found, handles = {}, []
    modules = dict(model.named_modules())

    def keep(name):
        def hook(_, __, output):
            found[name] = output.detach().float().cpu()

        return hook

    try:
        for name in names:
            handles.append(modules[name].register_forward_hook(keep(name)))
        yield found
    finally:
        for handle in handles:
            handle.remove()


def activations(model, image: torch.Tensor):
    """Return features, logits and softmax for one standardized CHW image."""
    training = model.training
    model.eval()
    device = next(model.parameters()).device
    try:
        with capture(model) as found, torch.inference_mode():
            logits = model(image[None].to(device)).float().cpu()[0]
    finally:
        model.train(training)
    return {k: v[0].numpy() for k, v in found.items()}, logits, logits.softmax(0)


def scaled(x) -> np.ndarray:
    """Map one array to 0..255. Constant arrays become black."""
    x = np.asarray(x, np.float32)
    low, high = float(x.min()), float(x.max())
    if high - low < 1e-12:
        return np.zeros(x.shape, np.uint8)
    return ((x - low) / (high - low) * 255).astype(np.uint8)


def paste(card, image, x, y, w, h=None):
    h = h or w
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    card[y : y + h, x : x + w] = cv2.resize(
        image, (w, h), interpolation=cv2.INTER_NEAREST
    )


def gallery(card, maps, x, y, columns, cell, gap=4):
    """Draw channels in order. Each tile has its own brightness scale."""
    for i, channel in enumerate(maps):
        row, col = divmod(i, columns)
        paste(
            card, scaled(channel), x + col * (cell + gap), y + row * (cell + gap), cell
        )


def heading(card, title, note, y=42):
    label(card, title, 24, y, 0.8, WHITE, 2)
    label(card, note, 24, y + 28, 0.48, MINT)


def feature_card(maps, name, note, limit=64):
    shown = maps[:limit]
    columns = 16 if len(shown) > 32 else 8
    cell = 62 if columns == 16 else 120
    rows = (len(shown) + columns - 1) // columns
    card = panel(120 + rows * (cell + 4), 48 + columns * (cell + 4))
    size = "x".join(map(str, maps.shape))
    heading(card, f"{name}   {size}", f"{note}   /   first {len(shown)} channels")
    gallery(card, shown, 24, 96, columns, cell)
    return card


def kernel_card(model, note):
    kernels = model.block1.conv1.weight.detach().float().cpu().numpy()
    card = panel(410, 48 + 8 * 84)
    heading(card, f"block1.conv1 kernels   {len(kernels)} x 3 x 3 x 3", note)
    for i, kernel in enumerate(kernels[:32]):
        row, col = divmod(i, 8)
        rgb = scaled(kernel.transpose(1, 2, 0))
        paste(card, rgb[:, :, ::-1], 24 + col * 84, 90 + row * 78, 72)
    return card


def architecture_card(info):
    """Boxes scale with spatial size, widths with channel count."""
    card = panel(470, 1240)
    heading(
        card,
        f"{info['model']}   /   {info['parameters']:,} parameters",
        f"{info['macs_per_image'] / 1e6:.1f} M MACs per image",
    )
    outputs = {r["name"]: r["output"][1:] for r in info["layers"]}
    stages = [("INPUT", [3, 64, 64], "RGB")]
    for i in range(1, 5):
        last = f"block{i}.pool" if f"block{i}.pool" in outputs else f"block{i}.relu2"
        notes = "2 x (Conv BN ReLU)" + (" + Pool" if last.endswith("pool") else "")
        stages.append((f"BLOCK {i}", outputs[last], notes))
    stages += [
        ("AVG POOL", outputs["pool"], "+ Flatten, Dropout"),
        ("LOGITS", outputs["classifier"], "Linear"),
    ]
    x = 34
    for i, (name, dims, note) in enumerate(stages):
        channels = dims[0]
        side = dims[1] if len(dims) == 3 else 1
        h, w = max(12, side * 3), max(12, int(channels**0.5 * 6))
        top = 250 - h // 2
        cv2.rectangle(card, (x, top), (x + w, top + h), PANEL, -1)
        cv2.rectangle(card, (x, top), (x + w, top + h), MINT, 2)
        label(card, name, x, 384, 0.5, WHITE)
        label(card, " x ".join(map(str, dims)), x, 408, 0.46, MUTED)
        label(card, note, x, 430, 0.36, MUTED)
        if i < len(stages) - 1:
            cv2.arrowedLine(
                card, (x + w + 8, 250), (x + 158, 250), MUTED, 1, cv2.LINE_AA
            )
        x += 174
    return card


def numbers(card, values, x, y, cell=54, marked=None):
    for (r, c), value in np.ndenumerate(np.asarray(values)):
        a, b = x + c * cell, y + r * cell
        active = marked is not None and marked[r, c]
        cv2.rectangle(card, (a, b), (a + cell - 3, b + cell - 3), PANEL, -1)
        if active:
            cv2.rectangle(card, (a, b), (a + cell - 3, b + cell - 3), MINT, 2)
        label(card, f"{value:g}", a + 9, b + 33, 0.55, WHITE)


def convolution_card(rgb):
    """Apply a hand-written vertical edge kernel to a real training square."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    tensor = torch.from_numpy(gray)[None, None]
    out = torch.nn.functional.conv2d(
        tensor, torch.from_numpy(kernel)[None, None], padding=1
    )[0, 0].numpy()
    card = panel(410, 1130)
    heading(card, "Convolution", "HAND-WRITTEN SOBEL KERNEL / NOT LEARNED")
    for x, name, image in (
        (24, "INPUT  64 x 64", gray),
        (550, "RESPONSE  64 x 64", out),
        (840, "AFTER RELU", np.maximum(out, 0)),
    ):
        label(card, name, x, 108, 0.48, MUTED)
        paste(card, scaled(image), x, 120, 264)
    label(card, "KERNEL  3 x 3", 330, 152, 0.48, MUTED)
    numbers(card, kernel, 330, 164)
    return card


def relu_card():
    values = np.array([[-2, 1, 0.5], [3, -1, -0.2], [0, 2, -4]])
    card = panel(320, 620)
    heading(card, "ReLU(x) = max(0, x)", "NUMERICAL EXAMPLE")
    label(card, "INPUT", 40, 106, 0.48, MUTED)
    numbers(card, values, 40, 118)
    cv2.arrowedLine(card, (236, 196), (316, 196), MINT, 2, cv2.LINE_AA)
    label(card, "OUTPUT", 350, 106, 0.48, MUTED)
    numbers(card, np.maximum(values, 0), 350, 118, marked=values > 0)
    return card


def pooling_card():
    values = np.array([[1, 3, 2, 0], [4, 2, 1, 5], [0, 1, 7, 2], [2, 6, 3, 3]])
    blocks = values.reshape(2, 2, 2, 2).swapaxes(1, 2).reshape(2, 2, 4)
    pooled = blocks.max(-1)
    marked = values == np.kron(pooled, np.ones((2, 2), int))
    card = panel(370, 620)
    heading(card, "MaxPool2d(2, 2)", "NUMERICAL EXAMPLE / MARKED VALUES ARE KEPT")
    label(card, "INPUT  4 x 4", 40, 106, 0.48, MUTED)
    numbers(card, values, 40, 118, marked=marked)
    cv2.arrowedLine(card, (286, 226), (366, 226), MINT, 2, cv2.LINE_AA)
    label(card, "OUTPUT  2 x 2", 400, 160, 0.48, MUTED)
    numbers(card, pooled, 400, 172, marked=np.ones((2, 2), bool))
    return card


def _plot(card, x, y, w, h, title, xs, ys, top, form):
    """One series per panel, a zero baseline and direct end label."""
    label(card, title, x, y - 14, 0.5, WHITE)
    for k in range(5):
        level = y + h - round(h * k / 4)
        cv2.line(card, (x, level), (x + w, level), PANEL, 1)
        label(card, form.format(top * k / 4), x - 50, level + 4, 0.38, MUTED)
    left, right = xs[0], max(xs[-1], xs[0] + 1)
    points = [
        (
            x + round(w * (a - left) / (right - left)),
            y + h - round(h * min(b / top, 1)),
        )
        for a, b in zip(xs, ys, strict=True)
    ]
    cv2.polylines(card, [np.array(points, np.int32)], False, MINT, 2, cv2.LINE_AA)
    cv2.circle(card, points[-1], 4, MINT, -1, cv2.LINE_AA)
    label(card, form.format(ys[-1]), points[-1][0] + 9, points[-1][1] + 4, 0.42)
    label(card, str(left), x, y + h + 20, 0.38, MUTED)
    label(card, f"step {xs[-1]}", x + w - 44, y + h + 20, 0.38, MUTED)


def learning_card(report):
    history = report["history"]
    steps = [r["step"] for r in history]
    evaluated = [r for r in history if r["eval_accuracy"] is not None]
    es = [r["step"] for r in evaluated]
    loss = [r["loss"] for r in history]
    norms = [r["gradient_norm"] for r in history]
    card = panel(760, 1130)
    heading(
        card,
        f"Tiny-subset check   /   {report['samples']} training squares",
        "MEMORIZATION ONLY / NOT GENERALIZATION",
    )
    _plot(card, 80, 136, 400, 240, "Train-mode loss", steps, loss, max(loss), "{:.2f}")
    _plot(
        card,
        630,
        136,
        400,
        240,
        "Train-mode accuracy",
        steps,
        [r["accuracy"] for r in history],
        1.0,
        "{:.2f}",
    )
    _plot(
        card,
        80,
        464,
        400,
        240,
        "Gradient norm",
        steps,
        norms,
        max(norms),
        "{:.2f}",
    )
    _plot(
        card,
        630,
        464,
        400,
        240,
        "Eval-mode accuracy, same squares",
        es,
        [r["eval_accuracy"] for r in evaluated],
        1.0,
        "{:.2f}",
    )
    return card


def gradient_card(report):
    """Dots on a logarithmic axis, because layer norms span several decades."""
    rows = report["parameters"]
    logs = np.log10([max(r["norm"], 1e-12) for r in rows])
    low, high = int(np.floor(logs.min())), int(np.ceil(logs.max()))
    high = max(high, low + 1)
    card = panel(150 + 24 * len(rows), 960)
    heading(card, "Gradient L2 norm per parameter", "FIRST BACKWARD PASS / LOG SCALE")
    left, width, bottom = 240, 600, 100 + 24 * len(rows)
    for power in range(low, high + 1):
        x = left + round(width * (power - low) / (high - low))
        cv2.line(card, (x, 92), (x, bottom), PANEL, 1)
        label(card, f"1e{power}", x - 14, bottom + 20, 0.4, MUTED)
    for i, (row, value) in enumerate(zip(rows, logs, strict=True)):
        y = 106 + 24 * i
        x = left + round(width * (value - low) / (high - low))
        label(card, row["name"], 24, y + 4, 0.42, WHITE)
        cv2.circle(card, (x, y), 5, MINT, -1, cv2.LINE_AA)
        label(card, f"{row['norm']:.2e}", 866, y + 4, 0.4, MUTED)
    return card


def output_rows(card, logits, probabilities, x, y, truth=None):
    """Draw logits and softmax as text plus one bar per class."""
    label(card, "CLASS", x, y, 0.45, MUTED)
    label(card, "LOGIT", x + 190, y, 0.45, MUTED)
    label(card, "SOFTMAX", x + 280, y, 0.45, MUTED)
    for item in CLASSES:
        row = y + 30 + 30 * item.id
        p = float(probabilities[item.id])
        color = MINT if item.id == truth else WHITE
        label(card, f"{item.id:02} {item.name}", x, row, 0.47, color)
        label(card, f"{float(logits[item.id]):+.3f}", x + 190, row, 0.47, color)
        cv2.rectangle(card, (x + 280, row - 13), (x + 520, row + 3), PANEL, -1)
        cv2.rectangle(
            card, (x + 280, row - 13), (x + 280 + round(240 * p), row + 3), MINT, -1
        )
        label(card, f"{p:.3f}", x + 532, row, 0.47, color)
    label(card, "Mint class = manifest label", x, y + 440, 0.42, MUTED)
