"""Turkish figures, galleries and the Phase 8.2 report."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import cv2
import matplotlib
import numpy as np
from matplotlib.figure import Figure

from chessvision.dataset import manifest as io
from chessvision.dataset.board_renderer import render
from chessvision.dataset.classes import CLASSES
from chessvision.dataset.models import Recipe
from chessvision.dataset.piece_assets import STYLES
from chessvision.dataset.themes import THEMES
from chessvision.ml.training.analysis import turkish
from chessvision.ml.training.reporting import (
    BLUE,
    COLORS,
    INK,
    MUTED,
    ORANGE,
    STYLE,
    _figure,
    _save,
    _table,
    confusion_plots,
    pct,
    tr,
)

from . import artwork
from .analysis import Results, compare, confusion_groups, summary_rows
from .board_view import (
    confidence_board,
    frames,
    original,
    predicted_board,
    square_at,
)
from .generation import DOMAINS, read_rgb, unsheet
from .metrics import THRESHOLDS

SHOWN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9"


def _tile(symbol: str, style: str, background, size=96) -> np.ndarray:
    sprite = artwork.scaled(symbol, style, size)
    tile = np.full((size, size, 3), background, np.uint8)
    rest = 255 - sprite[:, :, 3:4].astype(np.uint16)
    tile = sprite[:, :, :3] + (tile * rest // 255).astype(np.uint8)
    return cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)


def _panel(figure, rows, columns, index, image, title):
    axis = figure.add_subplot(rows, columns, index)
    axis.imshow(image)
    axis.axis("off")
    axis.set_title(title, fontsize=9, color=INK)


def design_galleries(folder: Path) -> list[Path]:
    """Compare known and new artwork. Uses no model and no prediction."""
    paths = []
    with matplotlib.rc_context(STYLE):
        figure = Figure(figsize=(13, 11.5), layout="constrained")
        axis = figure.subplots()
        lines = []
        for style in artwork.ALL_STYLES:
            tones = ((190, 215, 235), (110, 150, 180))
            lines.append(
                np.hstack(
                    [
                        _tile(c.symbol, style, tones[c.id % 2])
                        for c in CLASSES
                        if c.symbol
                    ]
                )
            )
        axis.imshow(np.vstack(lines))
        axis.grid(visible=False)
        axis.set_yticks(
            [96 * i + 48 for i in range(10)],
            [
                f"{s} ({'bilinen' if s in STYLES else 'yeni'})"
                for s in artwork.ALL_STYLES
            ],
        )
        axis.set_xticks(
            [96 * i + 48 for i in range(12)],
            [c.turkish.replace(" ", "\n") for c in CLASSES[1:]],
        )
        axis.xaxis.tick_top()
        axis.tick_params(length=0, colors=INK)
        for side in axis.spines.values():
            side.set_visible(False)
        axis.set_title("Eğitimde görülen beş taş stili ve beş yeni stil")
        paths.append(folder / "piece_styles.png")
        _save(figure, paths[-1])

        board = chess.Board(SHOWN)
        for name, themes, styles, title in (
            ("known_themes", tuple(THEMES), STYLES, "Eğitimde görülen on tema"),
            (
                "new_themes",
                tuple(artwork.NEW_THEMES),
                STYLES,
                "Beş yeni tema, bilinen taşlarla",
            ),
            (
                "new_themes_new_styles",
                tuple(artwork.NEW_THEMES),
                artwork.NEW_STYLES,
                "Beş yeni tema, yeni taşlarla",
            ),
        ):
            rows = -(-len(themes) // 5)
            figure = Figure(figsize=(16, 3.6 * rows + 0.4), layout="constrained")
            for i, theme in enumerate(themes):
                style = styles[i % len(styles)]
                view = render(
                    board, Recipe(theme, style, 640, "white"), artwork.Artwork
                )
                _panel(
                    figure,
                    rows,
                    5,
                    i + 1,
                    cv2.cvtColor(view.image, cv2.COLOR_BGR2RGB),
                    f"{theme} / {style}",
                )
            figure.suptitle(title, color=INK)
            paths.append(folder / f"{name}.png")
            _save(figure, paths[-1])

        # Measured square colors document each theme next to its picture.
        figure = Figure(figsize=(9, 6), layout="constrained")
        axis = figure.subplots()
        names = list(artwork.ALL_THEMES)
        for i, name in enumerate(names):
            for color, y in zip(artwork.ALL_THEMES[name][:2], (0, 1), strict=True):
                value = np.uint8([[color]])
                gray = int(cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)[0, 0])
                axis.plot(
                    gray,
                    i,
                    "os"[y],
                    markersize=13,
                    color=np.array(color[::-1]) / 255,
                    markeredgecolor=MUTED,
                )
        axis.set_yticks(
            range(len(names)),
            [f"{n} ({'bilinen' if n in THEMES else 'yeni'})" for n in names],
        )
        axis.invert_yaxis()
        axis.set_xlim(0, 255)
        axis.set_xlabel("Gri ton parlaklığı (daire: açık kare, kare: koyu kare)")
        axis.set_title("Temaların açık ve koyu kare parlaklığı")
        paths.append(folder / "theme_brightness.png")
        _save(figure, paths[-1])
    return paths


DOMAIN_TEXT = dict(
    D1="D1\nbilinen taş\nbilinen tema",
    D2="D2\nyeni taş\nbilinen tema",
    D3="D3\nbilinen taş\nyeni tema",
    D4="D4\nyeni taş\nyeni tema",
)
MEASURE_TEXT = dict(
    accuracy="Doğruluk (bütün kareler)",
    macro_f1="Makro F1",
    occupied_accuracy="Dolu kare doğruluğu",
    exact_accuracy="Tam tahta doğruluğu",
)
GROUP_TEXT = dict(
    high_confidence="Yüksek güvenli yanlışlar (olasılık en az 0,90)",
    king_queen="Şah ve vezir karışıklığı",
    bishop_pawn="Fil ve piyon karışıklığı",
    rook_pawn="Kale ve piyon karışıklığı",
    knight_other="At hataları",
    white_black="Beyaz ve siyah karışıklığı",
    occupied_as_empty="Boş sanılan taşlar",
    incorrect="Bütün yanlışlar, her stil ve sınıftan örnek",
)


def _name(found, model):
    return f"{model} ({found.protocol['models'][model]['augmentation'].upper()})"


def _bars(axis, found, values, spans=None, digits=1, labels=True):
    """values[model] is a list over domains, in percent."""
    n = len(found.models)
    width = 0.8 / n
    for i, m in enumerate(found.models):
        x = np.arange(len(values[m])) + (i - (n - 1) / 2) * width
        axis.bar(x, values[m], width * 0.92, color=COLORS[m], label=_name(found, m))
        top = np.array(values[m], float)
        if spans:
            low, high = np.array(spans[m]).T
            axis.vlines(x, low, high, color=INK, linewidth=1.2)
            top = np.maximum(top, high)
        if labels:
            for a, b, v in zip(x, top, values[m], strict=True):
                axis.annotate(
                    tr(v, digits),
                    (a, b),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=INK,
                )
    axis.grid(axis="x", visible=False)


def metric_plots(found, folder: Path) -> None:
    cells = found.uncertainty["cells"]
    for name, text in MEASURE_TEXT.items():
        figure, (axis,) = _figure(1, 9, 5)
        values = {
            m: [100 * cells[f"{m}/{d}"][name]["value"] for d in DOMAINS]
            for m in found.models
        }
        spans = {
            m: [[100 * v for v in cells[f"{m}/{d}"][name]["interval"]] for d in DOMAINS]
            for m in found.models
        }
        _bars(axis, found, values, spans)
        axis.set_xticks(range(4), DOMAIN_TEXT.values())
        axis.set_ylim(0, 124)
        axis.set_yticks(range(0, 101, 20))
        axis.set_ylabel(f"{text} (%)")
        axis.set_title(f"{text}, konum bazlı %95 güven aralığıyla")
        axis.legend(ncols=3, loc="upper center")
        _save(figure, folder / f"{name}.png")

    for file, title, pairs in (
        (
            "known_vs_unseen_styles",
            "Bilinen taş çiziminden yeni taş çizimine geçiş",
            (
                ("Bilinen temalarda", "D1", "D2"),
                ("Yeni temalarda", "D3", "D4"),
            ),
        ),
        (
            "known_vs_unseen_themes",
            "Bilinen temadan yeni temaya geçiş",
            (("Bilinen taşlarda", "D1", "D3"), ("Yeni taşlarda", "D2", "D4")),
        ),
    ):
        ends = ("bilinen", "yeni")
        figure, axes = _figure(2, 10, 4.8)
        for axis, (text, a, b) in zip(axes, pairs, strict=True):
            for i, m in enumerate(found.models):
                values = [
                    100 * cells[f"{m}/{d}"]["occupied_accuracy"]["value"]
                    for d in (a, b)
                ]
                axis.plot(
                    (0, 1),
                    values,
                    marker=("o", "s", "^")[i % 3],
                    markersize=8,
                    color=COLORS[m],
                    label=_name(found, m),
                )
                if values[1] < 99.9:
                    axis.annotate(
                        "%" + tr(values[1], 1),
                        (1, values[1]),
                        xytext=(9, -3),
                        textcoords="offset points",
                        color=INK,
                    )
            if min(v for line in axis.lines for v in line.get_ydata()) > 99.9:
                axis.text(0.5, 92, "Üç çizgi de %100'de", ha="center", color=MUTED)
            axis.set_xlim(-0.2, 1.35)
            axis.set_ylim(0, 105)
            axis.set_xticks((0, 1), [f"{a}\n{ends[0]}", f"{b}\n{ends[1]}"])
            axis.set_ylabel("Dolu kare doğruluğu (%)")
            axis.set_title(text)
        axes[0].legend(loc="lower left")
        figure.suptitle(title, color=INK)
        _save(figure, folder / f"{file}.png")

    figure, axes = _figure(2, 11, 4.8)
    for axis, name in zip(axes, ("occupied_accuracy", "exact_accuracy"), strict=True):
        effects = {
            m: [
                found.uncertainty["domain_effects"][f"{m}/{d}-D1"][name]
                for d in ("D2", "D3", "D4")
            ]
            for m in found.models
        }
        values = {m: [-100 * e["value"] + 0.0 for e in v] for m, v in effects.items()}
        spans = {
            m: [[-100 * e["interval"][1], -100 * e["interval"][0]] for e in v]
            for m, v in effects.items()
        }
        _bars(axis, found, values, spans)
        axis.set_xticks(range(3), [DOMAIN_TEXT[d] for d in ("D2", "D3", "D4")])
        axis.set_ylim(0, 112)
        axis.set_ylabel("D1'e göre kayıp (yüzde puanı)")
        axis.set_title(MEASURE_TEXT[name])
    axes[0].legend()
    figure.suptitle("Alan kayması ne kadar kaybettiriyor?", color=INK)
    _save(figure, folder / "degradation.png")

    figure, axes = _figure(2, 11, 4.6)
    for axis, d in zip(axes, ("D2", "D4"), strict=True):
        values = {
            m: [
                h["errors"]
                for h in found.metrics[f"{m}/{d}"]["confidence"]["high_confidence"]
            ]
            for m in found.models
        }
        _bars(axis, found, values, digits=0)
        axis.set_xticks(range(4), [f"≥ 0,{round(100 * t)}" for t in THRESHOLDS])
        axis.set_xlabel("Birinci sınıf olasılığı")
        axis.set_ylabel("Yanlış kare sayısı (12.800 karede)")
        axis.set_title(f"{d}: yüksek güvenli hatalar")
    axes[0].legend()
    _save(figure, folder / "high_confidence_errors.png")


def _heatmap(axis, values, rows, columns, digits=0, size=8):
    values = np.array(values, float)
    axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.grid(visible=False)
    for (i, j), v in np.ndenumerate(values):
        text = "" if np.isnan(v) else tr(100 * v, digits)
        color = "white" if v > 0.55 else INK
        axis.text(j, i, text, ha="center", va="center", color=color, fontsize=size)
    axis.set_yticks(range(len(rows)), rows)
    axis.set_xticks(range(len(columns)), columns)
    axis.tick_params(length=0)


def heatmaps(found, result, folder: Path) -> None:
    keys = [(m, d) for d in DOMAINS for m in found.models]
    columns = [f"{d}\n{m}" for m, d in keys]
    recall = {(r["model"], r["domain"], r["class_name"]): r for r in result["classes"]}
    for key, text in (("recall", "Recall"), ("precision", "Precision"), ("f1", "F1")):
        figure, (axis,) = _figure(1, 10, 6)
        _heatmap(
            axis,
            [[recall[m, d, c.name][key] for m, d in keys] for c in CLASSES],
            [c.turkish for c in CLASSES],
            columns,
        )
        axis.set_title(f"Sınıf bazında {text} (%), sütunlar alan ve model")
        _save(figure, folder / f"class_{key}_heatmap.png")

    for field, title, known, new in (
        ("styles", "Taş stili", STYLES, artwork.NEW_STYLES),
        ("themes", "Tema", tuple(THEMES), tuple(artwork.NEW_THEMES)),
    ):
        found_rows = {(r["model"], r["domain"], r["value"]): r for r in result[field]}
        names = known + new
        for key, text in (
            ("occupied_accuracy", "dolu kare doğruluğu"),
            ("exact_accuracy", "tam tahta doğruluğu"),
        ):
            figure, (axis,) = _figure(1, 10, 1.4 + 0.42 * len(names))
            values = [
                [found_rows.get((m, d, n), {}).get(key, np.nan) for m, d in keys]
                for n in names
            ]
            rows = [f"{n} ({'bilinen' if n in known else 'yeni'})" for n in names]
            _heatmap(axis, values, rows, columns, int(key == "exact_accuracy"))
            axis.set_title(
                f"{title} bazında {text} (%). Boş hücre o alanda kullanılmadı"
            )
            _save(figure, folder / f"{field}_{key}_heatmap.png")

    table = {
        (r["model"], r["domain"], r["style"], r["class_name"]): r
        for r in result["style_types"]
    }
    for d in ("D2", "D4"):
        figure, axes = _figure(len(found.models), 17, 6)
        for axis, m in zip(axes, found.models, strict=True):
            values = [
                [
                    np.nan
                    if (r := table.get((m, d, s, c.name), {})).get("recall") is None
                    else r["recall"]
                    for s in artwork.NEW_STYLES
                ]
                for c in CLASSES[1:]
            ]
            _heatmap(axis, values, [c.turkish for c in CLASSES[1:]], artwork.NEW_STYLES)
            axis.set_title(f"Model {_name(found, m)}")
        figure.suptitle(f"{d}: stil ve sınıf bazında recall (%)", color=INK)
        _save(figure, folder / f"style_class_recall_{d}.png")


def confidence_plots(found, folder: Path) -> None:
    for d in ("D2", "D4"):
        figure, axes = _figure(len(found.models), 15, 5)
        for axis, m in zip(axes, found.models, strict=True):
            c = found.metrics[f"{m}/{d}"]["confidence"]
            rows = [r for r in c["occupied_reliability"] if r["count"]]
            axis.plot((0, 100), (0, 100), color=MUTED, linewidth=1, linestyle="--")
            axis.plot(
                [100 * r["confidence"] for r in rows],
                [100 * r["accuracy"] for r in rows],
                marker="o",
                color=COLORS[m],
            )
            for r in rows:
                axis.annotate(
                    str(r["count"]),
                    (100 * r["confidence"], 100 * r["accuracy"]),
                    xytext=(6, -11),
                    textcoords="offset points",
                    fontsize=7,
                    color=MUTED,
                )
            axis.set_xlim(0, 104)
            axis.set_ylim(0, 104)
            axis.set_xlabel("Ortalama güven (%)")
            axis.set_ylabel("Gerçek doğruluk (%)")
            axis.set_title(
                f"Model {_name(found, m)}, ECE %{tr(100 * c['occupied_ece'], 1)}"
            )
        figure.suptitle(
            f"{d}: dolu karelerde güvenilirlik diyagramı. Kesik çizgi kusursuz "
            "kalibrasyon, sayılar kare adedi",
            color=INK,
        )
        _save(figure, folder / f"reliability_{d}.png")

        figure, axes = _figure(len(found.models), 15, 4.4)
        edges = np.linspace(0, 1, 26)
        for axis, m in zip(axes, found.models, strict=True):
            y = found.labels[d]
            top = found.probabilities[m, d].max(-1)[y > 0]
            right = (found.predicted(m, d) == y)[y > 0]
            for mask, color, text in (
                (right, BLUE, "Doğru"),
                (~right, ORANGE, "Yanlış"),
            ):
                count, _ = np.histogram(top[mask], edges)
                axis.stairs(count, 100 * edges, color=color, linewidth=2, label=text)
            axis.set_yscale("symlog", linthresh=1)
            axis.set_ylim(0, 5000)
            axis.set_xlabel("Birinci sınıf olasılığı (%)")
            axis.set_ylabel("Dolu kare sayısı (log ölçek)")
            axis.set_title(f"Model {_name(found, m)}")
        axes[0].legend(loc="upper left")
        figure.suptitle(f"{d}: doğru ve yanlış tahminlerde güven dağılımı", color=INK)
        _save(figure, folder / f"confidence_{d}.png")

        figure, axes = _figure(len(found.models), 15, 4.4)
        for axis, m in zip(axes, found.models, strict=True):
            b = found.metrics[f"{m}/{d}"]["boards"]
            axis.bar(range(65), b["histogram"], 0.85, color=COLORS[m])
            axis.set_xlim(-0.8, 21)
            axis.set_xticks(range(0, 21, 5))
            axis.set_ylim(0, 60)
            axis.grid(axis="x", visible=False)
            axis.set_xlabel("Tahtadaki yanlış kare sayısı")
            axis.set_ylabel("Tahta sayısı (200 tahtada)")
            axis.set_title(
                f"Model {_name(found, m)}, ortalama {tr(b['mean_errors'], 2)}"
            )
        figure.suptitle(f"{d}: tahta başına hata dağılımı", color=INK)
        _save(figure, folder / f"board_errors_{d}.png")


def confusion_figures(found, model: str, folder: Path) -> None:
    epoch = found.protocol["models"][model]["epoch"]
    for d in DOMAINS:
        matrix = np.array(found.metrics[f"{model}/{d}"]["squares"]["confusion"])
        confusion_plots(
            matrix, f"{d}, model {_name(found, model)}", epoch, folder / f"{model}_{d}"
        )


def error_items(found, model: str, domain: str) -> list[dict]:
    """Every wrong square with the values shown in galleries and CSV files."""
    y, p = found.labels[domain], found.probabilities[model, domain]
    z = p.argmax(-1)
    rows = []
    for i, j in np.argwhere(z != y):
        b = found.boards[domain][i]
        order = np.argsort(-p[i, j], kind="stable")
        rows.append(
            dict(
                board=int(i),
                index=int(j),
                board_id=b["board_id"],
                position_id=b["position_id"],
                coordinate=chess.square_name(
                    square_at(int(j), b["recipe"]["orientation"])
                ),
                style=b["recipe"]["style"],
                theme=b["recipe"]["theme"],
                true_id=int(y[i, j]),
                predicted_id=int(z[i, j]),
                true=CLASSES[y[i, j]].name,
                predicted=CLASSES[z[i, j]].name,
                confidence=float(p[i, j, order[0]]),
                second=CLASSES[order[1]].name,
                second_confidence=float(p[i, j, order[1]]),
            )
        )
    return sorted(rows, key=lambda r: -r["confidence"])


def _diverse(rows: list[dict], limit: int) -> list[dict]:
    """One example per drawing and confusion first, then the most confident."""
    seen, first, rest = set(), [], []
    for r in rows:
        key = r["style"], r["true"], r["predicted"]
        (rest if key in seen else first).append(r)
        seen.add(key)
    return (first + rest)[:limit]


def error_galleries(found, model: str, folder: Path, limit=24) -> dict:
    counts = {}
    for d in ("D2", "D4"):
        items = error_items(found, model, d)
        io.write_csv(_made(folder) / f"errors_{model}_{d}.csv", items)
        for name, title in GROUP_TEXT.items():
            if name == "incorrect":
                rows = items
            elif name == "high_confidence":
                rows = [r for r in items if r["confidence"] >= 0.9]
            else:
                rows = [
                    r
                    for r in items
                    if confusion_groups([r["true_id"]], [r["predicted_id"]])[name]
                ]
            counts[f"{d}/{name}"] = len(rows)
            shown = _diverse(rows, limit)
            if not shown:
                continue
            columns = min(6, max(3, len(shown)))
            lines = -(-len(shown) // columns)
            figure = Figure(
                figsize=(2.3 * columns, 3 * lines + 0.7), layout="constrained"
            )
            axes = np.atleast_1d(figure.subplots(lines, columns)).ravel()
            for axis in axes:
                axis.axis("off")
            for axis, r in zip(axes, shown, strict=False):
                pair = r["board_id"].partition("_")[2]
                sheet = read_rgb(found.dataset / f"squares/{d}/{pair}.png")
                axis.imshow(unsheet(sheet)[r["index"]], interpolation="nearest")
                axis.set_title(
                    f"Gerçek: {turkish(r['true'])}\n"
                    f"Tahmin: {turkish(r['predicted'])} {tr(r['confidence'], 2)}\n"
                    f"2.: {turkish(r['second'])} {tr(r['second_confidence'], 2)}\n"
                    f"{r['style']} / {r['theme']}\n{pair} {r['coordinate']}",
                    fontsize=7.5,
                )
            figure.suptitle(
                f"{d}, model {_name(found, model)}: {title} "
                f"({len(shown)} / {len(rows)} örnek)",
                fontsize=11,
            )
            _save(figure, folder / f"{model}_{d}_{name}.png")
    return counts


def _made(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def board_figure(found, model: str, domain: str, index: int, path: Path) -> None:
    b = found.boards[domain][index]
    y, p = found.labels[domain][index], found.probabilities[model, domain][index]
    z = p.argmax(-1)
    wrong = z != y
    image = original(found.dataset, b, 640)
    panels = (
        (image, "Özgün tahta (gerçek konum)"),
        (predicted_board(z, b, 640), "Modelin okuduğu tahta"),
        (
            frames(image, y > 0, wrong),
            f"Yeşil doğru, kırmızı çarpı yanlış ({int(wrong.sum())} hata)",
        ),
        (confidence_board(p.max(-1), wrong, 640), "Güven (%), çerçeveli: yanlış"),
    )
    figure = Figure(figsize=(18, 5.2), layout="constrained")
    for i, (picture, title) in enumerate(panels):
        _panel(figure, 1, 4, i + 1, picture[:, :, ::-1], title)
    r = b["recipe"]
    figure.suptitle(
        f"{domain} {b['pair_id']}, model {_name(found, model)}, "
        f"{r['style']} / {r['theme']}, {r['resolution']} piksel",
        color=INK,
    )
    _save(figure, path)


def board_figures(found, folder: Path) -> list[str]:
    """Fixed selection rules, so examples are not hand-picked."""
    chosen = []
    last = found.models[-1]
    for d in ("D2", "D4"):
        y = found.labels[d]
        errors = {m: (found.predicted(m, d) != y).sum(1) for m in found.models}
        for m in found.models:
            order = np.argsort(errors[m], kind="stable")
            for name, i in (("worst", order[-1]), ("median", order[len(order) // 2])):
                chosen.append((m, d, int(i), f"{d}_{m}_{name}.png"))
        exact = np.flatnonzero(errors[last] == 0)
        if len(exact):
            full = max(exact, key=lambda i: (y[i] > 0).sum())
            for m in found.models:
                chosen.append((m, d, int(full), f"{d}_same_board_{m}.png"))
    for m, d, i, name in chosen:
        board_figure(found, m, d, i, folder / name)
    return [c[3] for c in chosen]


def write_comparison(folder: Path) -> dict:
    """CSV and JSON tables. Uses stored logits only."""
    found = Results(folder)
    result = compare(found)
    tables = folder / "tables"
    tables.mkdir(exist_ok=True)
    io.write_csv(tables / "summary.csv", summary_rows(found))
    for name in (
        "degradation",
        "paired",
        "styles",
        "themes",
        "classes",
        "style_types",
        "style_level",
    ):
        io.write_csv(tables / f"{name}.csv", result[name])
    intervals = [
        dict(
            section=section,
            comparison=key,
            measure=measure,
            value=e["value"],
            low=e["interval"][0],
            high=e["interval"][1],
        )
        for section in ("cells", "domain_effects", "model_differences")
        for key, entries in found.uncertainty[section].items()
        for measure, e in entries.items()
    ]
    io.write_csv(tables / "intervals.csv", intervals)
    io.write(tables / "comparison.json", dict(result, summary=summary_rows(found)))
    return result


def comparison_table(folder: Path) -> str:
    return _table(
        [
            "Alan",
            "Model",
            "Doğruluk",
            "Makro F1",
            "Dolu kare",
            "Tam tahta",
            "Kayıp",
            "ECE",
        ],
        [
            [
                r["domain"],
                r["model"],
                pct(r["accuracy"]),
                tr(r["macro_f1"]),
                pct(r["occupied_accuracy"]),
                pct(r["exact_accuracy"], 1),
                tr(r["loss"]),
                tr(r["ece"]),
            ]
            for r in summary_rows(Results(folder))
        ],
    )


def _span(entry, digits=1) -> str:
    low, high = entry["interval"]
    return (
        f"{tr(100 * entry['value'], digits)} "
        f"[{tr(100 * low, digits)}; {tr(100 * high, digits)}]"
    )


def markdown(found, result, folder: Path) -> str:
    u = found.uncertainty
    summary = summary_rows(found)
    parts = [
        "# Faz 8.2 görülmemiş stil raporu",
        f"Veri `{found.protocol['dataset']}`, eğitim çalışması "
        f"`{found.protocol['training_run']}`. Bütün kareler sentetiktir. Bu sonuçlar "
        "gerçek ekran başarısı değildir. Üst sınır %100, 9.251 / 12.800 kare boştur, "
        "bu yüzden asıl ölçüt dolu kare doğruluğudur.",
        comparison_table(folder),
        "## Dolu kare ayrıntısı\n\n"
        + _table(
            [
                "Alan",
                "Model",
                "Boş",
                "Beyaz",
                "Siyah",
                "Taş türü",
                "Taş rengi",
                "Doluluk",
            ],
            [
                [
                    r["domain"],
                    r["model"],
                    *(
                        pct(r[k])
                        for k in (
                            "empty_accuracy",
                            "white_accuracy",
                            "black_accuracy",
                            "piece_type_accuracy",
                            "piece_color_accuracy",
                            "occupancy_accuracy",
                        )
                    ),
                ]
                for r in summary
            ],
        ),
        "## Tahta düzeyi\n\n"
        + _table(
            ["Alan", "Model", "0 hata", "1", "2", "≥3", "Ortalama", "Medyan", "En çok"],
            [
                [
                    r["domain"],
                    r["model"],
                    *(
                        pct(r[k], 1)
                        for k in (
                            "exact_accuracy",
                            "one_error",
                            "two_errors",
                            "three_or_more",
                        )
                    ),
                    tr(r["mean_errors"], 2),
                    tr(r["median_errors"], 1),
                    r["max_errors"],
                ]
                for r in summary
            ],
        ),
        "## Güven ve kalibrasyon\n\n"
        + _table(
            [
                "Alan",
                "Model",
                "Güven (doğru)",
                "Güven (yanlış)",
                "Dolu ECE",
                "Brier",
                "Hata ≥0,80",
                "≥0,90",
                "≥0,95",
                "≥0,99",
            ],
            [
                [
                    r["domain"],
                    r["model"],
                    tr(r["confidence_correct"]),
                    tr(r["confidence_incorrect"]),
                    tr(r["occupied_ece"]),
                    tr(r["brier"]),
                    *(r[f"errors_at_{t}"] for t in (80, 90, 95, 99)),
                ]
                for r in summary
            ],
        ),
        "## Alan etkisi (yüzde puanı, %95 aralık)\n\n"
        + _table(
            ["Fark", "Dolu kare", "Makro F1", "Tam tahta"],
            [
                [
                    k,
                    *(
                        _span(v[n])
                        for n in ("occupied_accuracy", "macro_f1", "exact_accuracy")
                    ),
                ]
                for k, v in u["domain_effects"].items()
            ],
        ),
        "## Model farkları (yüzde puanı, %95 aralık)\n\n"
        + _table(
            ["Fark", "Dolu kare", "Makro F1", "Tam tahta", "ECE"],
            [
                [
                    k,
                    *(
                        _span(v[n])
                        for n in (
                            "occupied_accuracy",
                            "macro_f1",
                            "exact_accuracy",
                            "ece",
                        )
                    ),
                ]
                for k, v in u["model_differences"].items()
            ],
        ),
        f"Aralıklar {u['clusters']} konum üzerinden eşleştirilmiş küme bootstrap ile, "
        f"{u['replicates']} tekrarla hesaplandı. Her model tek tohumla eğitildi, bu "
        "yüzden aralıklar eğitim rastgeleliğini ve başka taş stillerini kapsamaz.",
    ]
    parts.append(
        "## Stil düzeyinde belirsizlik\n\nBirim konum değil, taş stilidir (n = 5). "
        "Aralık benzer stillerin ortalaması içindir. Tek bir yeni stil bunun "
        "dışına düşebilir.\n\n"
        + _table(
            ["Değer", "Alan", "Ortalama (puan)", "En düşük stil", "En yüksek stil"],
            [
                [
                    r["name"],
                    r["domain"],
                    _span(dict(value=r["mean"], interval=[r["low"], r["high"]])),
                    tr(100 * r["minimum"], 1),
                    tr(100 * r["maximum"], 1),
                ]
                for r in result["style_level"]
            ],
        )
    )
    for field, title in (("styles", "Taş stili"), ("themes", "Tema")):
        parts.append(
            f"## {title}\n\n"
            + _table(
                [title, "Alan", "Model", "Dolu kare", "Taş türü", "Renk", "Tam tahta"],
                [
                    [
                        r["value"],
                        r["domain"],
                        r["model"],
                        pct(r["occupied_accuracy"]),
                        pct(r["piece_type_accuracy"]),
                        pct(r["piece_color_accuracy"]),
                        pct(r["exact_accuracy"], 1),
                    ]
                    for r in result[field]
                ],
            )
        )
    for d in ("D2", "D4"):
        for m in found.models:
            parts.append(
                f"## {d}, model {m}: en sık karışıklıklar\n\n"
                + _table(
                    ["Gerçek", "Tahmin", "Kare", "Sınıfın payı"],
                    [
                        [
                            turkish(r["true"]),
                            turkish(r["predicted"]),
                            r["count"],
                            pct(r["share_of_class"], 1),
                        ]
                        for r in result["confusions"][f"{m}/{d}"]
                    ],
                )
            )
    return "\n\n".join(parts) + "\n"


def _job(folder: Path, name: str, model: str | None):
    """One independent part of the report, run in its own process."""
    found = Results(folder)
    with matplotlib.rc_context(STYLE):
        if name == "summary":
            result = compare(found)
            metric_plots(found, folder / "plots")
            heatmaps(found, result, folder / "plots")
            confidence_plots(found, folder / "plots")
        elif name == "boards":
            return name, board_figures(found, folder / "board_views")
        else:
            confusion_figures(found, model, folder / "plots/confusion")
            return model, error_galleries(found, model, folder / "errors")
    return name, None


def report(folder: Path, workers: int = 4) -> Path:
    """Draw everything from stored outputs and write the Turkish report."""
    result = write_comparison(folder)
    found = Results(folder)
    jobs = [("summary", None), ("boards", None)]
    jobs += [("model", m) for m in found.models]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = [pool.submit(_job, folder, *job) for job in jobs]
            outputs = dict(f.result() for f in done)
    else:
        outputs = dict(_job(folder, *job) for job in jobs)
    io.write(folder / "errors/counts.json", {m: outputs[m] for m in found.models})
    path = folder / "report.md"
    io.atomic(path, markdown(found, result, folder).encode("utf8"))
    return path
