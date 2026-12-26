"""Turkish figures and tables of one experiment. Pictures of boards stay local."""

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.evaluation.board_view import confidence_board, frames
from chessvision.evaluation.real.importer import read_image
from chessvision.evaluation.real.views import drawn, letter
from chessvision.visualization.render import label

from ..training.reporting import AQUA as GREEN
from ..training.reporting import (
    BLUE,
    INK,
    LABELS,
    ORANGE,
    STYLE,
    _figure,
    _save,
    _table,
    confusion_plots,
    pct,
    tr,
)
from . import selection as chosen
from .campaign import FOLDER, cached
from .protocol import STRATEGIES, load, plan_of, run_name

VIOLET = "#6b4fbb"
COLORS = dict(model_c=GREEN, scratch=BLUE, fine_tune=ORANGE, template=VIOLET)
NAMES = dict(
    model_c="Model C (genel)",
    scratch="Sıfırdan eğitim",
    fine_tune="İnce ayar",
    template="Şablon eşleştirme",
    template_real="Şablon (yalnız gerçek kareler)",
)
DASHES = ("-", (0, (5, 2)), (0, (1.5, 1.5)))
NUMERIC = "charts"  # Numbers only. Everything outside this folder shows boards.


def title(name: str) -> str:
    """Turkish method name, with the seed for a single run."""
    if name in NAMES:
        return NAMES[name]
    strategy, seed = name.rsplit("_seed", 1)
    return f"{NAMES[strategy]}, tohum {seed}"


def main_methods(result: dict) -> dict[str, str]:
    """The four compared methods and the stored name of each."""
    return dict(
        model_c="model_c", **{s: result["representatives"][s] for s in STRATEGIES}
    ) | dict(template="template")


def curves(run: Path, folder: Path) -> None:
    seeds = plan_of(load(run)).seeds
    histories = {
        (s, n): io.read(run / "runs" / run_name(s, n) / "history.json")
        for s in STRATEGIES
        for n in seeds
    }
    sets = dict(
        training_curves=(
            ("train_loss", "Eğitim kaybı (log ölçek)", True),
            ("train_accuracy", "Eğitim doğruluğu", False),
        ),
        validation_curves=(
            ("val_loss", "Doğrulama kaybı (log ölçek)", True),
            ("val_macro_f1", "Doğrulama makro F1", False),
        ),
        gradients_and_rate=(
            ("gradient_norm_mean", "Ortalama gradyan normu (log ölçek)", True),
            ("learning_rate", "Öğrenme oranı (log ölçek)", True),
        ),
    )
    for name, panels in sets.items():
        figure, axes = _figure(2, 11, 4.4)
        for axis, (key, text, log) in zip(axes, panels, strict=True):
            for (strategy, seed), history in histories.items():
                axis.plot(
                    [r["epoch"] for r in history],
                    [r[key] for r in history],
                    color=COLORS[strategy],
                    linestyle=DASHES[seeds.index(seed) % len(DASHES)],
                    linewidth=1.6,
                    label=title(run_name(strategy, seed)),
                )
            axis.set_xlabel("Epoch")
            axis.set_title(text)
            if log:
                axis.set_yscale("log")
        axes[1].legend(fontsize=8)
        _save(figure, folder / f"{name}.png")


def seed_plot(result: dict, folder: Path) -> None:
    """Every run as one point. The numbers are square errors, not percentages."""
    names = [n for n in result["methods"] if "_seed" in n]
    figure, axes = _figure(2, 11, 3.8)
    for axis, key, text in (
        (axes[0], "errors", f"Yanlış kare ({result['squares']} karede)"),
        (axes[1], "loss", "Son ölçüm kaybı (log ölçek)"),
    ):
        for y, name in enumerate(names):
            m = result["methods"][name]
            value = m["squares"]["errors"] if key == "errors" else m["loss"]
            color = COLORS[name.rsplit("_seed", 1)[0]]
            axis.plot(value, y, "o", color=color, markersize=9)
            text_value = str(value) if key == "errors" else f"{value:.2g}"
            axis.annotate(
                text_value.replace(".", ","),
                (value, y),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=INK,
            )
        axis.set_yticks(range(len(names)), [title(n) for n in names])
        axis.invert_yaxis()
        axis.set_xlabel(text)
        axis.margins(x=0.18, y=0.12)
    most = max(result["methods"][n]["squares"]["errors"] for n in names)
    axes[0].set_xlim(-0.5, max(1.2 * most, 5))
    axes[0].xaxis.get_major_locator().set_params(integer=True)
    axes[1].set_xscale("log")
    axes[1].set_yticklabels([])
    figure.suptitle("Tohumlar arası fark, ayrılmış tahtalar")
    _save(figure, folder / "seed_comparison.png")


def method_plot(result: dict, folder: Path) -> None:
    names = main_methods(result)
    figure, axes = _figure(4, 13, 3.4)
    parts = (
        ("Kare", lambda m: m["squares"]["accuracy"]),
        ("Dolu kare", lambda m: m["squares"]["occupied_accuracy"]),
        ("Boş kare", lambda m: m["squares"]["empty_accuracy"]),
        ("Eksiksiz tahta", lambda m: m["boards"]["exact_accuracy"]),
    )
    for n, (axis, (text, value)) in enumerate(zip(axes, parts, strict=True)):
        for y, (role, name) in enumerate(names.items()):
            v = 100 * value(result["methods"][name])
            axis.barh(y, v, color=COLORS[role], height=0.5)
            axis.text(v + 2, y, tr(v, 1), va="center", color=INK, fontsize=9)
        axis.set_yticks(range(len(names)), [NAMES[r] for r in names] if not n else [])
        axis.invert_yaxis()
        axis.set_xlim(0, 125)
        axis.set_xticks((0, 50, 100))
        axis.grid(axis="y", visible=False)
        axis.set_title(f"{text} (%)", fontsize=10)
    _save(figure, folder / "method_comparison.png")


def class_plot(result: dict, folder: Path) -> None:
    """Recall as one-hue heat map with numbers in every cell."""
    names = main_methods(result)
    values = np.array(
        [
            [c["recall"] for c in result["methods"][n]["squares"]["classes"]]
            for n in names.values()
        ]
    )
    figure, (axis,) = _figure(1, 12, 3.4)
    axis.grid(visible=False)
    axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        color = "white" if v > 0.5 else INK
        axis.text(j, i, tr(100 * v, 0), ha="center", va="center", color=color)
    support = result["methods"]["model_c"]["squares"]["classes"]
    ticks = [f"{t}\n({c['support']})" for t, c in zip(LABELS, support, strict=True)]
    axis.set_xticks(range(13), ticks, fontsize=8)
    axis.set_yticks(range(len(names)), [NAMES[r] for r in names])
    axis.set_title("Sınıf bazında recall (%), parantezde kare sayısı")
    _save(figure, folder / "class_recall.png")


def confusions(result: dict, folder: Path) -> None:
    for role, name in main_methods(result).items():
        matrix = np.array(result["methods"][name]["squares"]["confusion"])
        target = folder / "confusion" / role
        confusion_plots(matrix, NAMES[role], None, target)


def pictures(run: Path, result: dict, folder: Path) -> None:
    """Board overlays and error galleries. Local only, never for Git."""
    size = 384
    names = main_methods(result)
    with np.load(run / FOLDER / "predictions.npz") as data:
        labels, squares = data["labels"], data["squares"]
        found = {r: data[f"{n}_ids"] for r, n in names.items()}
        chance = {
            r: data[f"{n}_probabilities"].max(-1)
            for r, n in names.items()
            if f"{n}_probabilities" in data
        }
    for b, row in enumerate(result["boards"]):
        image = cv2.resize(
            read_image(run / FOLDER / "boards" / f"{row['id']}.png"),
            (size, size),
            interpolation=cv2.INTER_AREA,
        )
        sheet = np.full((3 * size + 90, 4 * size + 50, 3), 255, np.uint8)
        for n, role in enumerate(names):
            wrong = found[role][b] != labels[b]
            tiles = [
                frames(image, np.ones(64, bool), wrong),
                drawn(found[role][b], row, size),
            ]
            if role in chance:
                tiles.append(confidence_board(chance[role][b], wrong, size))
            x = 10 + n * (size + 10)
            text = f"{names[role]}: {int(wrong.sum())} errors"
            label(sheet, text, x, 26, 0.55, (20, 20, 20))
            for k, tile in enumerate(tiles):
                y = 40 + k * (size + 10)
                sheet[y : y + size, x : x + size] = tile
        io.save_image(folder / "boards" / f"{row['id']}.png", sheet)
    for role in names:
        wrong = found[role] != labels
        order = np.argwhere(wrong)
        _gallery(folder / f"incorrect_{role}.png", order, squares, labels, found[role])
        if role in chance:
            right = np.argwhere(~wrong)
            score = chance[role][tuple(right.T)]
            weakest = right[np.argsort(score, kind="stable")[:40]]
            path = folder / f"least_confident_correct_{role}.png"
            _gallery(path, weakest, squares, labels, found[role], chance[role])


def _gallery(path, items, squares, labels, found, chance=None) -> None:
    if not len(items):
        return
    items = items[:80]
    columns, w, h = 10, 100, 122
    sheet = np.full((-(-len(items) // columns) * h, columns * w, 3), 255, np.uint8)
    for n, (b, i) in enumerate(items):
        y, x = n // columns * h, n % columns * w
        tile = cv2.resize(squares[b, i][:, :, ::-1], (96, 96))
        sheet[y + 2 : y + 98, x + 2 : x + 98] = tile
        text = f"{letter(labels[b, i])}>{letter(found[b, i])}"
        if chance is not None:
            text += f" {chance[b, i]:.3f}"
        label(sheet, text, x + 6, y + 114, 0.42, (20, 20, 20))
    io.save_image(path, sheet)


def rows(run: Path, result: dict) -> list[dict]:
    """One flat line per method for the comparison file."""
    latency = {}
    if (run / "benchmark.json").is_file():
        latency = io.read(run / "benchmark.json")["methods"]
    table = []
    for name, m in result["methods"].items():
        s, b, a = m["squares"], m["boards"], m["automatic"]

        def speed(place, name=name):
            found = latency.get(f"{name} {place}")
            return found and found["board"]["median_ms"]

        table.append(
            dict(
                method=name,
                square_accuracy=s["accuracy"],
                occupied_accuracy=s["occupied_accuracy"],
                empty_accuracy=s["empty_accuracy"],
                macro_f1=s["macro_f1"],
                piece_type_accuracy=s["piece_type_accuracy"],
                piece_color_accuracy=s["piece_color_accuracy"],
                errors=s["errors"],
                exact_boards=b["exact"],
                mean_errors=b["mean_errors"],
                max_errors=b["max_errors"],
                king_errors=m["king_errors"],
                false_occupied=m["false_occupied"],
                missed_occupied=m["missed_occupied"],
                loss=m.get("loss"),
                ece=m["confidence"]["ece"] if "confidence" in m else None,
                pipeline_detected=a["detected"],
                pipeline_square_accuracy=a["square_accuracy"],
                pipeline_exact=a["exact"],
                cpu_board_ms=speed("cpu"),
                cuda_board_ms=speed("cuda"),
            )
        )
    return table


def markdown(run: Path, result: dict) -> str:
    table = rows(run, result)
    boards = len(result["boards"])

    def ms(r):
        parts = [
            f"{tr(r[f'{k}_board_ms'], 2)} ms ({k.upper()})"
            for k in ("cuda", "cpu")
            if r[f"{k}_board_ms"]
        ]
        return ", ".join(parts) or "ölçülmedi"

    lines = [
        f"# {result['run']}",
        "",
        f"{boards} ayrılmış gerçek tahta, {result['squares']} kare. "
        "Doğrulanmış tahta sınırları.",
        "",
        _table(
            ("Yöntem", "Kare", "Dolu", "Boş", "Makro F1", "Eksiksiz tahta", "64 kare"),
            [
                (
                    title(r["method"]),
                    pct(r["square_accuracy"]),
                    pct(r["occupied_accuracy"]),
                    pct(r["empty_accuracy"]),
                    tr(r["macro_f1"]),
                    f"{r['exact_boards']} / {boards}",
                    ms(r),
                )
                for r in table
            ],
        ),
        "",
        "## Otomatik tahta tespitiyle",
        "",
        _table(
            ("Yöntem", "Bulunan tahta", "Kare", "Eksiksiz tahta"),
            [
                (
                    title(r["method"]),
                    f"{r['pipeline_detected']} / {boards}",
                    pct(r["pipeline_square_accuracy"]),
                    f"{r['pipeline_exact']} / {boards}",
                )
                for r in table
            ],
        ),
        "",
        "## Hatalar",
        "",
    ]
    for name in main_methods(result).values():
        errors = result["methods"][name]["errors"]
        text = ", ".join(
            f"{e['board']} {e['square']} ({letter(_id(e['truth']))}"
            f"→{letter(_id(e['predicted']))})"
            for e in errors[:40]
        )
        rest = f" … toplam {len(errors)}" if len(errors) > 40 else ""
        lines.append(f"- **{title(name)}:** {text or 'hata yok'}{rest}")
    return "\n".join(lines) + "\n"


def _id(name: str) -> int:
    return next(c.id for c in CLASSES if c.name == name)


def report(run: Path) -> Path:
    """Works from stored numbers. No model runs and no reserved board is opened."""
    with matplotlib.rc_context(STYLE):
        return _report(run)


def _report(run: Path) -> Path:
    folder = run / "report"
    curves(run, folder / NUMERIC)
    if (run / FOLDER / "results.json").is_file():
        result = cached(run)
        seed_plot(result, folder / NUMERIC)
        method_plot(result, folder / NUMERIC)
        class_plot(result, folder / NUMERIC)
        confusions(result, folder / NUMERIC)
        pictures(run, result, folder)
        io.write_csv(folder / "comparison.csv", rows(run, result))
        io.write_csv(
            folder / "per_board.csv",
            [
                dict(method=name, **row)
                for name, m in result["methods"].items()
                for row in m["per_board"]
            ],
        )
        io.atomic(folder / "report.md", markdown(run, result).encode("utf8"))
    else:
        chosen.read(run)
    return folder
