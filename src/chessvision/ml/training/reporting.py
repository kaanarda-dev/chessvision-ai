"""Turkish figures, galleries and the comparison report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from chessvision.dataset import manifest as io  # noqa: E402

from .analysis import (  # noqa: E402
    NAMES,
    collect,
    comparison_rows,
    error_groups,
    turkish,
)
from .monitoring import clock  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
COLORS = dict(A=BLUE, B=ORANGE, C=AQUA)
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
STYLE = {
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "savefig.facecolor": "white",
}
LABELS = [turkish(n) for n in NAMES]
GALLERIES = dict(
    incorrect="Yanlış sınıflandırmalar",
    high_confidence_incorrect="Yüksek güvenli yanlışlar (olasılık en az 0,90)",
    low_confidence_correct="Düşük güvenli doğrular (olasılık 0,70 altı)",
    white_black="Beyaz ve siyah karışıklığı",
    bishop_pawn="Fil ve piyon karışıklığı",
    king_queen="Şah ve vezir karışıklığı",
    empty_occupied="Boş ve dolu kare karışıklığı",
)
TITLES = dict(
    train_loss="Eğitim kaybı",
    val_loss="Doğrulama kaybı",
    train_accuracy="Eğitim doğruluğu",
    val_accuracy="Doğrulama doğruluğu",
    val_macro_f1="Doğrulama makro F1",
    learning_rate="Öğrenme oranı",
    gradient_norm_mean="Ortalama gradyan normu",
)


def tr(value, digits=4) -> str:
    return "yok" if value is None else f"{value:.{digits}f}".replace(".", ",")


def pct(value, digits=2) -> str:
    return "yok" if value is None else "%" + tr(100 * value, digits)


def _figure(columns=1, width=8.0, height=4.6):
    figure = Figure(figsize=(width, height), layout="constrained")
    axes = figure.subplots(1, columns, squeeze=False)[0]
    return figure, axes


def _save(figure, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)


def _values(history, key):
    return [r["epoch"] for r in history], [r[key] for r in history]


def _epochs(axis, label, log=False):
    axis.set_xlabel("Epoch")
    axis.set_ylabel(label)
    axis.xaxis.get_major_locator().set_params(integer=True)
    if log:
        axis.set_yscale("log")


def _lines(axis, series, label, log=False):
    """Draw recorded epochs only. A marker keeps single points visible."""
    for name, (xs, ys), color in series:
        axis.plot(xs, ys, color=color, label=name, marker="o", markersize=3)
    _epochs(axis, label, log)
    if len(series) > 1:
        axis.legend()


def experiment_plots(item: dict) -> None:
    history, spec = item["history"], item["spec"]
    folder = item["folder"] / "plots"
    best = item["metrics"]["best"]
    title = f"Deney {spec.key} ({spec.augmentation.upper()})"

    def pair(first, second):
        return [
            ("Eğitim", _values(history, first), BLUE),
            ("Doğrulama", _values(history, second), ORANGE),
        ]

    figure, (axis,) = _figure()
    _lines(axis, pair("train_loss", "val_loss"), "Çapraz entropi (log ölçek)", True)
    axis.set_title(f"{title}: eğitim ve doğrulama kaybı")
    _save(figure, folder / "loss.png")

    figure, axes = _figure(2, 11)
    for axis, low in zip(axes, (0, 0.9), strict=True):
        _lines(axis, pair("train_accuracy", "val_accuracy"), "Doğruluk")
        axis.set_ylim(low, 1.002)
    axes[0].set_title(f"{title}: doğruluk")
    axes[1].set_title("Yakınlaştırılmış: 0,90 ile 1,00 arası")
    _save(figure, folder / "accuracy.png")

    for key, name, log in (
        ("val_macro_f1", "Makro F1", False),
        ("learning_rate", "Öğrenme oranı", False),
    ):
        figure, (axis,) = _figure()
        _lines(axis, [(name, _values(history, key), BLUE)], name, log)
        axis.set_title(f"{title}: {TITLES[key]}")
        if key == "val_macro_f1":
            axis.axvline(best["epoch"], color=MUTED, linewidth=1, linestyle="--")
            axis.annotate(
                f"seçilen epoch {best['epoch']}",
                (best["epoch"], 0.02),
                xycoords=("data", "axes fraction"),
                xytext=(-6, 0),
                textcoords="offset points",
                ha="right",
                color=MUTED,
            )
        _save(figure, folder / f"{key.removeprefix('val_')}.png")

    figure, (axis,) = _figure()
    xs, mean = _values(history, "gradient_norm_mean")
    axis.fill_between(
        xs,
        _values(history, "gradient_norm_min")[1],
        _values(history, "gradient_norm_max")[1],
        color=BLUE,
        alpha=0.18,
        linewidth=0,
        label="Epoch içi en küçük ve en büyük",
    )
    axis.plot(xs, mean, color=BLUE, label="Ortalama")
    _epochs(axis, "Gradyan L2 normu (log ölçek)", True)
    axis.set_title(f"{title}: gradyan normu")
    axis.legend()
    _save(figure, folder / "gradient_norm.png")

    figure, (axis,) = _figure()
    gap = [100 * (r["train_accuracy"] - r["val_accuracy"]) for r in history]
    _lines(axis, [("Fark", (xs, gap), BLUE)], "Eğitim − doğrulama (yüzde puanı)")
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.set_title(f"{title}: genelleme farkı (eğitim modunda, artırmalı veri)")
    _save(figure, folder / "generalization_gap.png")

    classes = best["validation"]["classes"]
    for key, name in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
        figure, (axis,) = _figure(1, 8, 5.2)
        values = [c[key] for c in classes]
        axis.barh(LABELS, values, color=BLUE, height=0.62)
        for j, value in enumerate(values):
            axis.text(min(value, 1) + 0.008, j, tr(value, 3), va="center", color=INK)
        axis.invert_yaxis()
        axis.set_xlim(0, 1.1)
        axis.grid(axis="y", visible=False)
        axis.set_xlabel(f"{name} (doğrulama, sınıf başına 75 örnek)")
        axis.set_title(f"{title}: sınıf bazında {name}, epoch {best['epoch']}")
        _save(figure, folder / f"class_{key}.png")

    confusion_plots(np.array(best["confusion"]), title, best["epoch"], folder)


def confusion_plots(matrix, title: str, epoch: int | None, folder: Path) -> None:
    rates = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    for name, values, text in (
        ("confusion_matrix", matrix, lambda v: str(int(v))),
        ("confusion_matrix_normalized", rates, lambda v: tr(v, 2)),
    ):
        figure, (axis,) = _figure(1, 8.4, 7.4)
        axis.grid(visible=False)
        axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i, j in zip(*np.nonzero(values), strict=True):
            color = "white" if rates[i, j] > 0.5 else INK
            axis.text(j, i, text(values[i, j]), ha="center", va="center", color=color)
        axis.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
        axis.set_yticks(range(len(LABELS)), LABELS)
        axis.set_xlabel("Tahmin edilen sınıf")
        axis.set_ylabel("Gerçek sınıf")
        kind = "satır oranı" if "normalized" in name else "örnek sayısı"
        note = "" if epoch is None else f", epoch {epoch}"
        axis.set_title(f"{title}: karışıklık matrisi ({kind}){note}")
        _save(figure, folder / f"{name}.png")


def galleries(item: dict, dataset: Path, limit=24) -> dict[str, int]:
    """Write a gallery only for groups that contain examples."""
    counts = {}
    for name, rows in error_groups(item["predictions"]).items():
        counts[name] = len(rows)
        if not rows:
            continue
        shown = rows[:limit]
        columns = min(6, max(3, len(shown)))
        lines = -(-len(shown) // columns)
        figure = Figure(
            figsize=(2.3 * columns, 2.7 * lines + 0.7), layout="constrained"
        )
        axes = np.atleast_1d(figure.subplots(lines, columns)).ravel()
        for axis in axes:
            axis.axis("off")
        for axis, r in zip(axes, shown, strict=False):
            image = io.image(io.sample_path(dataset, r))
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
            axis.set_title(
                f"Gerçek: {turkish(r['true'])}\nTahmin: {turkish(r['predicted'])} "
                f"{tr(r['probability'], 2)}\n{r['theme']} / {r['style']}",
                fontsize=8,
            )
        figure.suptitle(
            f"Deney {item['spec'].key}: {GALLERIES[name]} "
            f"({len(shown)} / {len(rows)} örnek)",
            fontsize=11,
        )
        _save(figure, item["folder"] / "errors" / f"{name}.png")
    io.write(item["folder"] / "errors/counts.json", counts)
    return counts


def comparison_plots(result: dict, folder: Path) -> None:
    items = result["experiments"]

    def series(key, scale=1):
        return [
            (
                f"{k} ({v['spec'].augmentation.upper()})",
                (
                    [r["epoch"] for r in v["history"]],
                    [scale * r[key] for r in v["history"]],
                ),
                COLORS[k],
            )
            for k, v in items.items()
        ]

    for key, log in (
        ("train_loss", True),
        ("val_loss", True),
        ("gradient_norm_mean", True),
        ("learning_rate", False),
    ):
        figure, (axis,) = _figure()
        label = TITLES[key] + (" (log ölçek)" if log else "")
        _lines(axis, series(key), label, log)
        axis.set_title(f"Deney karşılaştırması: {TITLES[key]}")
        _save(figure, folder / f"{key}.png")
    for key in ("train_accuracy", "val_accuracy", "val_macro_f1"):
        figure, axes = _figure(2, 11)
        for axis, low in zip(axes, (0, 0.9), strict=True):
            _lines(axis, series(key), TITLES[key])
            axis.set_ylim(low, 1.002)
        axes[0].set_title(f"Deney karşılaştırması: {TITLES[key]}")
        axes[1].set_title("Yakınlaştırılmış: 0,90 ile 1,00 arası")
        _save(figure, folder / f"{key}.png")

    figure, (axis,) = _figure()
    gaps = [
        (
            f"{k} ({v['spec'].augmentation.upper()})",
            (
                [r["epoch"] for r in v["history"]],
                [100 * (r["train_accuracy"] - r["val_accuracy"]) for r in v["history"]],
            ),
            COLORS[k],
        )
        for k, v in items.items()
    ]
    _lines(axis, gaps, "Eğitim − doğrulama (yüzde puanı)")
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.set_title("Deney karşılaştırması: genelleme farkı")
    _save(figure, folder / "generalization_gap.png")

    figure, (axis,) = _figure(1, 8, 5.6)
    offsets = np.linspace(-0.22, 0.22, len(items)) if len(items) > 1 else [0]
    for offset, (k, v) in zip(offsets, items.items(), strict=True):
        f1 = [c["f1"] for c in v["metrics"]["best"]["validation"]["classes"]]
        axis.plot(
            f1,
            np.arange(len(f1)) + offset,
            "o",
            color=COLORS[k],
            markeredgecolor="white",
            markersize=8,
            label=f"{k} ({v['spec'].augmentation.upper()})",
        )
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.invert_yaxis()
    lowest = min(line.get_xdata().min() for line in axis.get_lines())
    axis.set_xlim(min(0.9, lowest - 0.02), 1.005)
    axis.set_xlabel("Doğrulama F1, seçilen epoch")
    axis.set_title("Deney karşılaştırması: sınıf bazında F1")
    axis.legend(loc="lower left")
    _save(figure, folder / "class_f1.png")

    active = {
        k: v for k, v in items.items() if v["rejections"]["all"]["rejected_attempts"]
    }
    if active:
        figure, (axis,) = _figure(1, 8, 6)
        height = 0.76 / len(active)
        for n, (k, v) in enumerate(active.items()):
            classes = v["rejections"]["classes"]
            axis.barh(
                np.arange(len(NAMES)) + (n - (len(active) - 1) / 2) * height,
                [classes[name]["rejected_attempt_pct"] for name in NAMES],
                height=height,
                color=COLORS[k],
                edgecolor="white",
                label=f"{k} ({v['spec'].augmentation.upper()})",
            )
        axis.set_yticks(range(len(LABELS)), LABELS)
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("Reddedilen artırma denemesi (%), bütün epoch'lar")
        axis.set_title("Deney karşılaştırması: sınıf bazında artırma retleri")
        axis.legend()
        _save(figure, folder / "rejections.png")
    # Without any variation in errors a scatter plot would only show a flat line.
    active = {
        k: v for k, v in active.items() if v["correlation"]["pearson_r"] is not None
    }
    scatter = folder / "rejection_vs_errors.png"
    scatter.unlink(missing_ok=True)
    if active:
        figure, axes = _figure(len(active), 5.5 * len(active), 4.8)
        for axis, (k, v) in zip(axes, active.items(), strict=True):
            rates = v["rejections"]["classes"]
            missed = v["metrics"]["best"]["validation"]["classes"]
            points = {}
            for name, c in zip(NAMES, missed, strict=True):
                x = rates[name]["rejected_attempt_pct"]
                axis.plot(x, c["missed"], "o", color=COLORS[k], markersize=8)
                points.setdefault(c["missed"], []).append((x, turkish(name)))
            for y, row in points.items():
                for n, (x, text) in enumerate(sorted(row)):
                    axis.annotate(
                        text,
                        (x, y),
                        xytext=(0, 9 + 11 * (n % 4)),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                        color=MUTED,
                    )
            axis.margins(0.12, 0.3)
            axis.yaxis.get_major_locator().set_params(integer=True)
            axis.set_xlabel("Reddedilen artırma denemesi (%)")
            axis.set_ylabel("Kaçırılan doğrulama örneği")
            r = v["correlation"]["pearson_r"]
            axis.set_title(f"Deney {k}: ret oranı ve hata (r = {tr(r, 2)})")
        _save(figure, scatter)


def _table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|---" + "|---:" * (len(header) - 1) + "|")
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def comparison_table(rows: list[dict]) -> str:
    fields = (
        ("Eğitim doğruluğu, seçilen epoch (artırmalı, train modu)",
         lambda r: pct(r["train_accuracy_at_best"])),
        ("Eğitim doğruluğu, seçilen epoch (artırmasız, eval modu)",
         lambda r: pct(r["clean_train_accuracy_at_best"])),
        ("Eğitim doğruluğu, son epoch", lambda r: pct(r["final_train_accuracy"])),
        ("Doğrulama doğruluğu", lambda r: pct(r["val_accuracy"])),
        ("Doğrulama makro F1", lambda r: tr(r["val_macro_f1"], 5)),
        ("Doğrulama kaybı", lambda r: tr(r["val_loss"], 5)),
        ("Hatalı doğrulama karesi (975 içinde)", lambda r: r["val_errors"]),
        ("Seçilen epoch", lambda r: r["best_epoch"]),
        ("Genelleme farkı (artırmasız, yüzde puanı)",
         lambda r: tr(100 * r["gap_clean"], 2)),
        ("Son epoch doğrulama doğruluğu", lambda r: pct(r["final_val_accuracy"])),
        ("Son epoch doğrulama kaybı", lambda r: tr(r["final_val_loss"], 5)),
        ("Toplam eğitim süresi", lambda r: clock(r["training_seconds"])),
        ("Tepe VRAM (MiB)", lambda r: tr(r["peak_vram_mib"], 0)),
    )  # fmt: skip
    names = [r["augmentation"].upper() for r in rows]
    return _table(
        ["Ölçüt", *names], [[name, *(f(r) for r in rows)] for name, f in fields]
    )


def markdown(result: dict, rows: list[dict], counts: dict) -> str:
    items = result["experiments"]
    info = result["info"]
    names = [v["spec"].augmentation.upper() for v in items.values()]
    chosen = items[result["candidate"]]
    classes = [
        [
            turkish(n),
            *(
                tr(v["metrics"]["best"]["validation"]["classes"][i]["f1"], 3)
                + f" ({v['metrics']['best']['validation']['classes'][i]['missed']})"
                for v in items.values()
            ),
        ]
        for i, n in enumerate(NAMES)
    ]
    colors = (("white", "Beyaz taş"), ("black", "Siyah taş"), ("empty", "Boş"))
    sides = [
        [text, *(pct(v["metrics"]["best"]["validation"]["groups"][g]["recall"])
                 for v in items.values())]
        for g, text in colors
    ]  # fmt: skip
    rejects = [
        [k, *(tr(v["rejections"]["groups"][g]["rejected_attempt_pct"], 2)
              for g in ("white", "black", "empty")),
         tr(v["rejections"]["all"]["fallback_pct"], 3),
         tr(v["correlation"]["pearson_r"], 2)]
        for k, v in items.items()
    ]  # fmt: skip
    pairs = [
        [k, p["only_first"], p["only_second"], tr(p["p_value"], 3)]
        for k, p in result["pairs"].items()
    ]
    errors = [[GALLERIES[g], *(counts[k][g] for k in items)] for g in GALLERIES]
    ceiling = all(r["val_errors"] == 0 for r in rows)
    yes = {True: "evet", False: "hayır"}
    parts = [
        f"# Faz 7 karşılaştırma raporu\n\nÇalışma: `{info['run_id']}`",
        "Bütün sayılar **sentetik doğrulama bölümüne** aittir. Test bölümü açılmadı. "
        "Gerçek ekran görüntüsü başarısı ölçülmedi. Tek tohum kullanıldığı için "
        "sıralama ön bulgudur.",
        f"**Önceden tanımlı ölçüte göre aday:** Deney {result['candidate']} "
        f"({chosen['spec'].augmentation.upper()}), epoch "
        f"{chosen['metrics']['best']['epoch']}.",
        *(
            [
                "**Tavan etkisi.** Bütün deneyler doğrulama karelerinin tamamını "
                "doğru bildi. Sıralamayı yalnızca kayıp belirledi. Bu küme "
                "profillerden birinin daha iyi olduğunu gösteremez."
            ]
            if ceiling
            else []
        ),
        "## Karşılaştırma\n\n" + comparison_table(rows),
        "## Eş kareler üzerinde fark\n\n"
        "Yalnızca birinin doğru bildiği kare sayısı ve iki yönlü işaret testi.\n\n"
        + _table(["Çift", "Yalnız ilki doğru", "Yalnız ikincisi doğru", "p"], pairs),
        "## Sınıf bazında F1 (parantezde kaçırılan örnek)\n\n"
        + _table(["Sınıf", *names], classes),
        "## Renk grupları, recall\n\n" + _table(["Grup", *names], sides),
        "## Artırma retleri (denemelerin yüzdesi, bütün epoch'lar)\n\n"
        + _table(["Deney", "Beyaz", "Siyah", "Boş", "Geri dönüş", "r"], rejects)
        + "\n\nr, 13 sınıfta ret oranı ile kaçırılan örnek sayısının Pearson "
        "katsayısıdır. Betimseldir, nedensellik göstermez.",
        "## Hata grupları\n\n" + _table(["Grup", *names], errors),
        "## Deney denetimleri\n\n"
        f"- Örnek sırası aynı: {yes[result['checks']['same_sample_order']]}\n"
        f"- Öğrenme oranları aynı: {yes[result['checks']['same_learning_rates']]}\n"
        f"- Ortak başlangıç özeti: `{result['checks']['initial_fingerprint']}`",
    ]
    return "\n\n".join(parts) + "\n"


def compare(run: Path) -> dict:
    """Write tables only. No drawing."""
    result = collect(run)
    rows = comparison_rows(result)
    folder = run / "comparison"
    io.write(
        folder / "summary.json",
        dict(
            run_id=result["info"]["run_id"],
            split="validation",
            candidate=result["candidate"],
            checks=result["checks"],
            pairs=result["pairs"],
            experiments=rows,
            analysis={
                k: {n: v[n] for n in ("rejections", "correlation", "themes", "styles")}
                for k, v in result["experiments"].items()
            },
        ),
    )
    io.write_csv(folder / "comparison.csv", rows)
    return dict(result=result, rows=rows)


def report(run: Path) -> Path:
    """Regenerate every figure, gallery and the Markdown comparison."""
    data = compare(run)
    result = data["result"]
    dataset = Path(result["info"]["dataset_path"])
    counts = {}
    with matplotlib.rc_context(STYLE):
        for key, item in result["experiments"].items():
            experiment_plots(item)
            counts[key] = galleries(item, dataset)
        comparison_plots(result, run / "comparison/plots")
    path = run / "comparison/report.md"
    io.atomic(path, markdown(result, data["rows"], counts).encode("utf8"))
    return path
