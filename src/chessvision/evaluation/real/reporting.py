"""Turkish figures, galleries and tables. Output stays next to the local data."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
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

from ..metrics import THRESHOLDS
from ..reporting import _bars, _diverse, _heatmap, _name, _panel
from .analysis import RealResults, compare, error_items
from .annotation import reference_squares
from .performance import STAGES
from .views import boundaries, confidence_board, crop, drawn, frames, small

NOTE = (
    "15 tahtanın hepsi başlangıç konumudur. Kareler bağımsız gözlem değildir. "
    "Bu sayılar genel oyun başarısı sayılamaz."
)
STAGE_TEXT = dict(
    load="Dosyadan okuma",
    detect="Tahta tespiti",
    grid="Izgara ve kareler",
    preprocess="Normalizasyon",
    inference="CNN, 64 kare",
    total="Toplam (okuma hariç)",
)


def synthetic(folder: Path) -> dict | None:
    """Stored Phase 8.2 metrics of the same checkpoints, if they exist."""
    run = folder.name.split("__", 1)[1]
    found = sorted((folder.parents[2] / "results").glob(f"*__{run}/metrics.json"))
    return io.read(found[-1]) if found else None


def gap_plot(found, folder: Path) -> None:
    old = synthetic(found.folder)
    names, values = [], {m: [] for m in found.models}
    if old:
        for d, text in (
            ("D1", "Sentetik\nbilinen stil"),
            ("D4", "Sentetik\nyeni stil"),
        ):
            names.append(text)
            for m in found.models:
                values[m].append(100 * old[f"{m}/{d}"]["squares"]["occupied_accuracy"])
    parts = [
        ("Gerçek zemin\nbilinen taş", "control"),
        ("Gerçek tahta\nreferans kutu", "reference"),
        ("Gerçek 3×3\nönizleme", "pieces"),
    ]
    for text, name in parts:
        if name in found.metrics[found.models[0]]:
            names.append(text)
            for m in found.models:
                value = found.metrics[m][name]["squares"]["occupied_accuracy"]
                values[m].append(100 * value)
    names.append("Gerçek tahta\nuçtan uca")
    for m in found.models:
        values[m].append(100 * found.metrics[m]["end_to_end"]["occupied_accuracy"])
    figure, (axis,) = _figure(1, 12, 5.4)
    _bars(axis, found, values)
    axis.set_xticks(range(len(names)), names)
    axis.set_ylim(0, 122)
    axis.set_yticks(range(0, 101, 20))
    axis.set_ylabel("Dolu kare doğruluğu (%)")
    axis.set_title("Sentetikten gerçeğe dolu kare doğruluğu")
    axis.legend(ncols=3, loc="upper center")
    _save(figure, folder / "synthetic_to_real.png")


def board_plots(found, result, folder: Path) -> None:
    ids = [r["id"] for r in found.rows["reference"]]
    names = [
        f"{r['id'][-2:]}  {r['style_id']} / {r['theme_id']}"
        for r in found.rows["reference"]
    ]
    table = {(r["model"], r["id"]): r for r in result["boards"]}
    columns, values = [], []
    for field, text in (
        ("occupied_accuracy", "referans"),
        ("automatic_occupied_accuracy", "uçtan uca"),
    ):
        for m in found.models:
            columns.append(f"{m}\n{text}")
            values.append([table[m, i][field] for i in ids])
    figure, (axis,) = _figure(1, 9, 1.6 + 0.42 * len(ids))
    _heatmap(axis, np.array(values).T, names, columns)
    axis.set_title("Tahta bazında dolu kare doğruluğu (%), taş stili / tema")
    _save(figure, folder / "boards.png")

    figure, axes = _figure(len(found.models), 15, 5)
    for axis, m in zip(axes, found.models, strict=True):
        z = found.probabilities[m, "reference"].argmax(-1)
        wrong = (z != found.labels["reference"]).mean(0).reshape(8, 8)
        _heatmap(axis, wrong, list("87654321"), list("abcdefgh"))
        axis.set_aspect("equal")
        axis.set_title(f"Model {_name(found, m)}")
    figure.suptitle("Kare bazında hata oranı (%), referans kutu", color=INK)
    _save(figure, folder / "square_errors.png")

    for field, text in (("styles", "Taş stili"), ("themes", "Tema")):
        rows = {(r["model"], r["value"]): r for r in result[field]}
        keys = sorted({r["value"] for r in result[field]})
        figure, axes = _figure(2, 12, 1.8 + 0.45 * len(keys))
        for axis, measure, title in zip(
            axes,
            ("occupied_accuracy", "empty_accuracy"),
            ("Dolu kare doğruluğu (%)", "Boş kare doğruluğu (%)"),
            strict=True,
        ):
            _heatmap(
                axis,
                [[rows[m, k][measure] for m in found.models] for k in keys],
                [f"{k} ({rows[found.models[0], k]['images']} tahta)" for k in keys],
                found.models,
            )
            axis.set_title(title)
        figure.suptitle(f"{text} bazında sonuç, referans kutu", color=INK)
        _save(figure, folder / f"{field}.png")


def class_plots(found, result, folder: Path) -> None:
    for name, text in (("reference", "tam tahtalar"), ("pieces", "3×3 önizlemeler")):
        rows = {
            (r["model"], r["class_name"]): r
            for r in result["classes"]
            if r["set"] == name
        }
        if not rows:
            continue
        figure, axes = _figure(3, 14, 6)
        for axis, key, title in zip(
            axes,
            ("recall", "precision", "f1"),
            ("Recall", "Precision", "F1"),
            strict=True,
        ):
            _heatmap(
                axis,
                [
                    [rows.get((m, c.name), {}).get(key, np.nan) for m in found.models]
                    for c in CLASSES
                ],
                [c.turkish for c in CLASSES],
                found.models,
            )
            axis.set_title(title)
        figure.suptitle(
            f"Sınıf bazında sonuç (%), {text}. Boş hücre: sınıf hiç yok", color=INK
        )
        _save(figure, folder / f"classes_{name}.png")
        for m in found.models:
            matrix = np.array(found.metrics[m][name]["squares"]["confusion"])
            confusion_plots(
                matrix,
                f"Gerçek {text}, model {_name(found, m)}",
                found.protocol["models"][m]["epoch"],
                folder / f"confusion/{m}_{name}",
            )


def preview_plots(found, result, folder: Path) -> None:
    if found.rows["pieces"]:
        rows = {(r["model"], r["id"]): r for r in result["previews"]}
        ids = [r["id"] for r in found.rows["pieces"]]
        kind = dict(valid_2d="", unusual_2d=" sıra dışı", cropped=" kırpık")
        half = -(-len(ids) // 2)
        figure, axes = _figure(2, 11, 1.6 + 0.36 * half)
        for axis, part in zip(axes, (ids[:half], ids[half:]), strict=True):
            if not part:
                axis.axis("off")
                continue
            _heatmap(
                axis,
                [[rows[m, i]["occupied_accuracy"] for m in found.models] for i in part],
                [i[-2:] + kind.get(found.records[i]["category"], "") for i in part],
                found.models,
            )
        figure.suptitle("3×3 önizlemelerde dolu kare doğruluğu (%)", color=INK)
        _save(figure, folder / "previews.png")
    if found.rows["backgrounds"]:
        rows = [r for r in result["backgrounds"] if not r["duplicate_of"]]
        bad = sorted({r["id"] for r in rows if r["false_occupied"]})
        if bad:
            count = {(r["model"], r["id"]): r["false_occupied"] for r in rows}
            figure, (axis,) = _figure(1, 8, 4.6)
            values = {m: [count[m, i] for i in bad] for m in found.models}
            _bars(axis, found, values, digits=0)
            axis.set_xticks(range(len(bad)), [f"zemin {i[-2:]}" for i in bad])
            axis.set_ylim(0, 11)
            axis.set_ylabel("Dolu sanılan boş kare (9 karede)")
            total = len({r["id"] for r in rows})
            axis.set_title(f"Hayalet taş görülen zeminler ({len(bad)} / {total} tema)")
            axis.legend(ncols=3, loc="upper center")
            _save(figure, folder / "false_occupancy.png")


def confidence_plots(found, folder: Path) -> None:
    n = len(found.models)
    figure, axes = _figure(n, 15, 5)
    for axis, m in zip(axes, found.models, strict=True):
        c = found.metrics[m]["reference"]["confidence"]
        rows = [r for r in c["occupied_reliability"] if r["count"]]
        axis.plot((0, 100), (0, 100), color=MUTED, linewidth=1, linestyle="--")
        x = [100 * r["confidence"] for r in rows]
        y = [100 * r["accuracy"] for r in rows]
        axis.plot(x, y, marker="o", color=COLORS[m])
        for a, b, r in zip(x, y, rows, strict=True):
            axis.annotate(
                str(r["count"]),
                (a, b),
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
        "Gerçek tahtalarda dolu karelerin güvenilirliği. Sayılar kare adedi", color=INK
    )
    _save(figure, folder / "reliability.png")

    figure, axes = _figure(n, 15, 4.4)
    edges = np.linspace(0, 1, 21)
    for axis, m in zip(axes, found.models, strict=True):
        y, p = found.labels["reference"], found.probabilities[m, "reference"]
        right = p.argmax(-1) == y
        for mask, color, text in ((right, BLUE, "Doğru"), (~right, ORANGE, "Yanlış")):
            count, _ = np.histogram(p.max(-1)[mask & (y > 0)], edges)
            axis.stairs(count, 100 * edges, color=color, linewidth=2, label=text)
        axis.set_xlabel("Birinci sınıf olasılığı (%)")
        axis.set_ylabel("Dolu kare sayısı")
        axis.set_title(f"Model {_name(found, m)}")
    axes[0].legend(loc="upper left")
    figure.suptitle("Doğru ve yanlış tahminlerde güven, dolu kareler", color=INK)
    _save(figure, folder / "confidence.png")

    figure, (axis,) = _figure(1, 8, 4.6)
    values = {
        m: [
            h["errors"]
            for h in found.metrics[m]["reference"]["confidence"]["high_confidence"]
        ]
        for m in found.models
    }
    _bars(axis, found, values, digits=0)
    axis.set_xticks(range(4), [f"≥ 0,{round(100 * t)}" for t in THRESHOLDS])
    axis.set_xlabel("Birinci sınıf olasılığı")
    axis.set_ylabel(f"Yanlış kare ({found.labels['reference'].size} karede)")
    axis.set_title("Yüksek güvenli hatalar, gerçek tahtalar")
    axis.legend()
    _save(figure, folder / "high_confidence_errors.png")


def latency_plot(found, folder: Path) -> None:
    path = found.folder / "performance.json"
    if not path.is_file():
        return
    data = io.read(path)
    names = [s for s in STAGES if s in data["stages"]]
    figure, (axis,) = _figure(1, 9, 4.4)
    for i, s in enumerate(names):
        v = data["stages"][s]
        axis.barh(i, v["median_ms"], 0.6, color=BLUE)
        axis.plot((v["median_ms"], v["p95_ms"]), (i, i), color=INK, linewidth=1.2)
        axis.annotate(
            f"{tr(v['median_ms'], 1)} (P95 {tr(v['p95_ms'], 1)})",
            (v["p95_ms"], i),
            xytext=(6, -4),
            textcoords="offset points",
            color=INK,
        )
    axis.set_yticks(range(len(names)), [STAGE_TEXT[s] for s in names])
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set_xlim(0, 1.35 * max(data["stages"][s]["p95_ms"] for s in names))
    axis.set_xlabel("Süre (ms). Çubuk medyan, çizgi P95")
    axis.set_title("Aşama süreleri, kayıtlı ekran görüntüleri")
    _save(figure, folder / "latency.png")


def detection_figure(found, folder: Path) -> None:
    rows = found.rows["reference"]
    lines = -(-len(rows) // 5)
    figure = Figure(figsize=(16, 3.5 * lines + 0.5), layout="constrained")
    for i, r in enumerate(rows):
        d = found.detections[r["id"]]
        text = f"IoU {tr(d['box_iou'], 3)}" if d["detected"] else "BULUNAMADI"
        view = boundaries(found, r, 480)[:, :, ::-1]
        _panel(figure, lines, 5, i + 1, view, f"{r['id']}: {text}")
    figure.suptitle(
        "Tahta sınırları. Yeşil: doğrulanmış referans, kırmızı: otomatik tespit",
        color=INK,
    )
    _save(figure, folder / "detections.png")


def board_figure(found, model: str, identifier: str, path: Path) -> None:
    """Screenshot, truth, prediction, errors and confidence of one board."""
    row = found.records[identifier]
    y, p = found.one(model, "reference", identifier)
    z = p.argmax(-1)
    wrong = z != y
    image = crop(found, row, row["box"], 640)
    auto = found.one(model, "automatic", identifier)
    text = (
        f"{int((auto[1].argmax(-1) != auto[0]).sum())} hata"
        if auto
        else "tahta bulunamadı"
    )
    figure = Figure(figsize=(21, 5.1), layout="constrained")
    for i, (picture, title) in enumerate(
        (
            (image, "Ekran görüntüsü, referans kutu"),
            (drawn(y, row, 640), "Doğru etiketler"),
            (drawn(z, row, 640), "Modelin okuduğu"),
            (
                frames(image, (y > 0) | wrong, wrong),
                f"Yeşil doğru, kırmızı çarpı yanlış ({int(wrong.sum())} hata)",
            ),
            (confidence_board(p.max(-1), wrong, 640), "Güven (%), çerçeveli: yanlış"),
        )
    ):
        _panel(figure, 1, 5, i + 1, picture[:, :, ::-1], title)
    figure.suptitle(
        f"{identifier}, model {_name(found, model)}, taş {row['style_id']}, tema "
        f"{row['theme_id']}. Referans kutu {int(wrong.sum())} hata, uçtan uca {text}",
        color=INK,
    )
    _save(figure, path)


def preview_gallery(found, model: str, path: Path) -> None:
    rows = found.rows["pieces"]
    if not rows:
        return
    lines = -(-len(rows) // 8)
    figure = Figure(figsize=(16, 2.3 * lines + 0.5), layout="constrained")
    for i, r in enumerate(rows):
        y, p = found.one(model, "pieces", r["id"])
        bad = int(((p.argmax(-1) != y) & (y >= 0)).sum())
        view = small(found, r, y, p, 300)[:, :, ::-1]
        _panel(figure, lines, 8, i + 1, view, f"{r['id'][-2:]}: {bad} hata")
    figure.suptitle(
        f"3×3 önizlemeler, model {_name(found, model)}. Çerçevesiz kare: belirsiz, "
        "ölçülmedi",
        color=INK,
    )
    _save(figure, path)


def gallery(found, items: list[dict], total: int, title: str, path: Path) -> None:
    if not items:
        return
    columns = min(6, max(3, len(items)))
    lines = -(-len(items) // columns)
    figure = Figure(figsize=(2.3 * columns, 3 * lines + 0.7), layout="constrained")
    axes = np.atleast_1d(figure.subplots(lines, columns)).ravel()
    cache = {}
    for axis in axes:
        axis.axis("off")
    for axis, r in zip(axes, items, strict=False):
        if r["id"] not in cache:
            cache[r["id"]] = reference_squares(found.root, found.records[r["id"]])
        axis.imshow(cache[r["id"]][r["index"]], interpolation="nearest")
        axis.set_title(
            f"Gerçek: {turkish(r['true'])}\n"
            f"Tahmin: {turkish(r['predicted'])} {tr(r['confidence'], 2)}\n"
            f"2.: {turkish(r['second'])} {tr(r['second_confidence'], 2)}\n"
            f"{r['id']} kare {r['index']}",
            fontsize=7.5,
        )
    figure.suptitle(f"{title} ({len(items)} / {total} örnek)", fontsize=11)
    _save(figure, path)


def galleries(found, model: str, folder: Path, limit=24) -> dict:
    """Error families, one gallery per true class and the most certain errors."""
    counts = {}
    sets = [n for n in ("reference", "pieces", "backgrounds") if found.rows[n]]
    items = [r for n in sets for r in error_items(found, model, n)]
    io.write_csv(_made(folder) / f"errors_{model}.csv", items)
    items.sort(key=lambda r: -r["confidence"])
    groups = {"high_confidence": [r for r in items if r["confidence"] >= 0.9]}
    for c in CLASSES:
        groups[f"class_{c.name}"] = [r for r in items if r["true"] == c.name]
    for name, rows in groups.items():
        counts[name] = len(rows)
        title = (
            "En az 0,90 güvenle yapılan hatalar"
            if name == "high_confidence"
            else f"Yanlış okunan: {turkish(name.removeprefix('class_'))}"
        )
        gallery(
            found,
            _diverse(rows, limit),
            len(rows),
            f"Model {_name(found, model)}: {title}",
            folder / f"{model}_{name}.png",
        )
    return counts


def _made(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_comparison(folder: Path) -> dict:
    """CSV and JSON tables from stored logits only."""
    result = compare(RealResults(folder))
    tables = _made(folder / "tables")
    for name, rows in result.items():
        if isinstance(rows, list):
            io.write_csv(tables / f"{name}.csv", rows)
    io.write(tables / "comparison.json", result)
    return result


def comparison_table(folder: Path) -> str:
    """The two required summary tables."""
    found = RealResults(folder)
    first, second = [], []
    for m in found.models:
        s, b = (found.metrics[m]["reference"][k] for k in ("squares", "boards"))
        e = found.metrics[m]["end_to_end"]
        ious = [d["box_iou"] for d in found.detections.values() if d["detected"]]
        first.append(
            [
                m,
                pct(s["accuracy"]),
                pct(s["occupied_accuracy"]),
                pct(s["empty_accuracy"]),
                tr(s["macro_f1"]),
                f"{b['exact']} / {b['boards']}",
            ]
        )
        second.append(
            [
                m,
                f"{e['detected']} / {e['boards']}",
                tr(float(np.mean(ious)) if ious else None),
                pct(e["occupied_accuracy"]),
                f"{e['exact']} / {e['boards']}",
            ]
        )
    return (
        "Yalnızca sınıflandırıcı (referans kutu)\n\n"
        + _table(
            ["Model", "Doğruluk", "Dolu kare", "Boş kare", "Makro F1", "Tam tahta"],
            first,
        )
        + "\n\nUçtan uca (otomatik kutu)\n\n"
        + _table(
            ["Model", "Tespit", "Ortalama tahta IoU", "Dolu kare", "Tam tahta"],
            second,
        )
    )


def markdown(found, result, folder: Path) -> str:
    parts = [
        "# Faz 8.3 gerçek görüntü raporu",
        f"Referans `{found.protocol['dataset']}`, eğitim çalışması "
        f"`{found.protocol['training_run']}`. {NOTE}",
        comparison_table(folder),
        "## Hatanın kaynağı (dolu kareler)\n\n"
        + _table(
            [
                "Model",
                "İkisi de doğru",
                "Sınıflandırıcı",
                "Yalnız konum",
                "Yalnız otomatik doğru",
                "Bulunamayan tahta",
            ],
            [
                [
                    m,
                    *(
                        found.metrics[m]["attribution"][k]["occupied"]
                        for k in (
                            "both_correct",
                            "classifier",
                            "localization",
                            "only_automatic_correct",
                            "missed_boards",
                        )
                    ),
                ]
                for m in found.models
            ],
        ),
        "## Tahtalar\n\n"
        + _table(
            ["Tahta", "Stil", "Tema", "Model", "Dolu", "Hata", "Uçtan uca", "IoU"],
            [
                [
                    r["id"],
                    r["style"],
                    r["theme"],
                    r["model"],
                    pct(r["occupied_accuracy"], 1),
                    r["errors"],
                    r["automatic_errors"] if r["detected"] else "bulunamadı",
                    tr(r["box_iou"], 3),
                ]
                for r in result["boards"]
            ],
        ),
    ]
    for title, field in (
        ("Taş stili", "styles"),
        ("Tema", "themes"),
        ("Kontrol: bilinen taş, gerçek zemin", "control_themes"),
        ("3×3 önizleme aileleri", "preview_families"),
    ):
        parts.append(
            f"## {title}\n\n"
            + _table(
                [
                    "Değer",
                    "Model",
                    "Görüntü",
                    "Dolu",
                    "Tür",
                    "Renk",
                    "Dolu sanılan boş",
                ],
                [
                    [
                        r["value"],
                        r["model"],
                        r["images"],
                        pct(r["occupied_accuracy"], 1),
                        pct(r["type_accuracy"], 1),
                        pct(r["color_accuracy"], 1),
                        r["false_occupied"],
                    ]
                    for r in result[field]
                ],
            )
        )
    parts.append(
        "## Güven (referans kutu)\n\n"
        + _table(
            ["Model", "Doğruda", "Yanlışta", "ECE", "Dolu ECE", "Brier", "≥ 0,90 hata"],
            [
                [
                    m,
                    tr(c["mean_confidence_correct"], 3),
                    tr(c["mean_confidence_incorrect"], 3),
                    tr(c["ece"], 3),
                    tr(c["occupied_ece"], 3),
                    tr(c["brier"], 3),
                    c["high_confidence"][1]["errors"],
                ]
                for m in found.models
                for c in (found.metrics[m]["reference"]["confidence"],)
            ],
        )
    )
    return "\n\n".join(parts) + "\n"


def _job(folder: Path, task: tuple) -> dict | None:
    """One independent piece of the report, run in its own process."""
    name, *rest = task
    found = RealResults(folder)
    plots = folder / "plots"
    with matplotlib.rc_context(STYLE):
        if name == "summary":
            result = compare(found)
            gap_plot(found, plots)
            board_plots(found, result, plots)
            preview_plots(found, result, plots)
        elif name == "classes":
            class_plots(found, compare(found), plots)
        elif name == "confidence":
            confidence_plots(found, plots)
            latency_plot(found, plots)
            detection_figure(found, plots)
        elif name == "boards":
            for r in found.rows["reference"]:
                path = folder / f"board_views/{rest[0]}_{r['id']}.png"
                board_figure(found, rest[0], r["id"], path)
        elif name == "galleries":
            path = folder / f"errors/{rest[0]}_previews.png"
            preview_gallery(found, rest[0], path)
            return {rest[0]: galleries(found, rest[0], folder / "errors")}
    return None


def report(folder: Path, workers=4) -> Path:
    """Every figure, gallery and table. Pictures never enter the repository."""
    result = write_comparison(folder)
    found = RealResults(folder)
    tasks = [("summary",), ("classes",), ("confidence",)]
    tasks += [(k, m) for k in ("boards", "galleries") for m in found.models]
    job = partial(_job, folder)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(job, tasks))
    else:
        done = [job(t) for t in tasks]
    counts = {}
    for part in done:
        counts.update(part or {})
    io.write(folder / "errors/counts.json", counts)
    path = folder / "report.md"
    io.atomic(path, markdown(found, result, folder).encode())
    return path


__all__ = ["comparison_table", "report", "write_comparison"]
