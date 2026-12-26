"""Breakdowns and paired comparisons from stored logits. No inference here."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES

from .generation import DOMAINS
from .metrics import THRESHOLDS, board_metrics, color, piece_type, square_metrics
from .uncertainty import sign_test, small_sample

PIECES = ("empty", "pawn", "knight", "bishop", "rook", "queen", "king")


class Results:
    """Stored outputs of one completed evaluation."""

    def __init__(self, folder: Path):
        if not (folder / "complete.json").is_file():
            raise ValueError(f"No completed evaluation in {folder}")
        self.folder = folder
        self.protocol = io.read(folder / "protocol.json")
        self.metrics = io.read(folder / "metrics.json")
        self.uncertainty = io.read(folder / "uncertainty.json")
        self.models = list(self.protocol["models"])
        self.dataset = Path(self.protocol["dataset_path"])
        rows = io.rows(self.dataset / "manifests/boards.jsonl")
        self.boards = {d: [b for b in rows if b["domain"] == d] for d in DOMAINS}
        self.positions = {
            p["pair_id"]: p for p in io.rows(self.dataset / "manifests/positions.jsonl")
        }
        self.labels, self.probabilities = {}, {}
        for d in DOMAINS:
            ids = [b["board_id"] for b in self.boards[d]]
            for m in self.models:
                with np.load(folder / f"{m}_{d}.npz") as data:
                    if data["board_ids"].tolist() != ids:
                        raise ValueError("Results do not match the dataset")
                    self.labels[d] = data["labels"]
                    logits = data["logits"].astype(np.float64)
                logits -= logits.max(-1, keepdims=True)
                p = np.exp(logits)
                self.probabilities[m, d] = p / p.sum(-1, keepdims=True)

    def predicted(self, model, domain):
        return self.probabilities[model, domain].argmax(-1)

    def recipe_values(self, domain, field):
        return np.array([b["recipe"][field] for b in self.boards[domain]])


def breakdown(found: Results, field: str) -> list[dict]:
    """field is style or theme. Empty squares are kept apart from pieces."""
    rows = []
    for d in DOMAINS:
        values = found.recipe_values(d, field)
        for m in found.models:
            z, p = found.predicted(m, d), found.probabilities[m, d]
            for value in dict.fromkeys(sorted(values)):
                own = values == value
                y = found.labels[d][own]
                s, b = square_metrics(y, z[own]), board_metrics(y, z[own])
                wrong = z[own] != y
                rows.append(
                    dict(
                        model=m,
                        domain=d,
                        value=str(value),
                        boards=b["boards"],
                        occupied=s["occupied"],
                        accuracy=s["accuracy"],
                        occupied_accuracy=s["occupied_accuracy"],
                        occupied_macro_f1=s["occupied_macro_f1"],
                        empty_accuracy=s["empty_accuracy"],
                        piece_type_accuracy=s["piece_type_accuracy"],
                        piece_color_accuracy=s["piece_color_accuracy"],
                        exact_accuracy=b["exact_accuracy"],
                        errors=s["errors"],
                        errors_at_90=int((wrong & (p[own].max(-1) >= 0.9)).sum()),
                    )
                )
    return rows


def class_rows(found: Results) -> list[dict]:
    return [
        dict(model=m, domain=d, **c)
        for d in DOMAINS
        for m in found.models
        for c in found.metrics[f"{m}/{d}"]["squares"]["classes"]
    ]


def style_type_rows(found: Results) -> list[dict]:
    """Recall by style, color and piece type. This locates the weak drawings."""
    rows = []
    for d in DOMAINS:
        styles = found.recipe_values(d, "style")
        y = found.labels[d]
        for m in found.models:
            z = found.predicted(m, d)
            for style in dict.fromkeys(sorted(styles)):
                own = (styles == style)[:, None]
                for c in CLASSES[1:]:
                    mask = own & (y == c.id)
                    n = int(mask.sum())
                    wrong = Counter(z[mask & (z != y)].tolist())
                    common = wrong.most_common(1)
                    rows.append(
                        dict(
                            model=m,
                            domain=d,
                            style=str(style),
                            class_name=c.name,
                            support=n,
                            recall=float((z[mask] == c.id).mean()) if n else None,
                            top_error=CLASSES[common[0][0]].name if common else "",
                            top_error_count=common[0][1] if common else 0,
                        )
                    )
    return rows


def confusion_groups(y, z) -> dict[str, int]:
    """Error families named in the plan. A square may belong to several."""
    y, z = np.asarray(y).ravel(), np.asarray(z).ravel()
    wrong = y != z
    a, b = piece_type(y), piece_type(z)

    def pair(first, second):
        i, j = PIECES.index(first), PIECES.index(second)
        return int((((a == i) & (b == j)) | ((a == j) & (b == i)))[wrong].sum())

    pieces = (y > 0) & (z > 0) & wrong
    return dict(
        king_queen=pair("king", "queen"),
        bishop_pawn=pair("bishop", "pawn"),
        rook_pawn=pair("rook", "pawn"),
        knight_other=int((pieces & (a != b) & ((a == 2) | (b == 2))).sum()),
        white_black=int((pieces & (color(y) != color(z))).sum()),
        same_type_other_color=int((pieces & (a == b)).sum()),
        occupied_as_empty=int(((y > 0) & (z == 0)).sum()),
        empty_as_occupied=int(((y == 0) & (z > 0)).sum()),
        all=int(wrong.sum()),
    )


def top_confusions(y, z, limit=10) -> list[dict]:
    y, z = np.asarray(y).ravel(), np.asarray(z).ravel()
    count = Counter(zip(y[y != z].tolist(), z[y != z].tolist(), strict=True))
    support = np.bincount(y, minlength=13)
    return [
        dict(
            true=CLASSES[a].name,
            predicted=CLASSES[b].name,
            count=n,
            share_of_class=n / int(support[a]),
        )
        for (a, b), n in count.most_common(limit)
    ]


def style_level(rows: list[dict], models: list[str]) -> list[dict]:
    """Treat each unseen style as one observation, for models and differences."""
    table = {
        (r["model"], r["domain"], r["value"]): r["occupied_accuracy"] for r in rows
    }
    result = []
    for d in ("D2", "D4"):
        styles = sorted({s for _, domain, s in table if domain == d})
        if len(styles) < 2:
            continue
        values = {m: np.array([table[m, d, s] for s in styles]) for m in models}
        for a, b in combinations(models, 2):
            values[f"{b}-{a}"] = values[b] - values[a]
        for name, v in values.items():
            result.append(dict(name=name, domain=d, **small_sample(v)))
    return result


def compare(found: Results) -> dict:
    """Degradation from D1 and paired differences between the models."""
    drop = []
    for m in found.models:
        base = found.metrics[f"{m}/D1"]
        for d in ("D2", "D3", "D4"):
            now = found.metrics[f"{m}/{d}"]

            def points(section, name, now=now, base=base):
                return 100 * (now[section][name] - base[section][name])

            drop.append(
                dict(
                    model=m,
                    domain=d,
                    accuracy_points=points("squares", "accuracy"),
                    occupied_accuracy_points=points("squares", "occupied_accuracy"),
                    macro_f1_points=points("squares", "macro_f1"),
                    exact_accuracy_points=points("boards", "exact_accuracy"),
                    ece_points=points("confidence", "ece"),
                )
            )
    paired = []
    for a, b in combinations(found.models, 2):
        for d in DOMAINS:
            y = found.labels[d]
            x, z = (found.predicted(k, d) == y for k in (a, b))
            pieces = y > 0
            paired.append(
                dict(
                    first=a,
                    second=b,
                    domain=d,
                    squares_only_first=int((x & ~z & pieces).sum()),
                    squares_only_second=int((z & ~x & pieces).sum()),
                    **{
                        f"boards_{k}": v
                        for k, v in sign_test(x.all(1), z.all(1)).items()
                    },
                )
            )
    styles = breakdown(found, "style")
    return dict(
        degradation=drop,
        paired=paired,
        styles=styles,
        style_level=style_level(styles, found.models),
        themes=breakdown(found, "theme"),
        classes=class_rows(found),
        style_types=style_type_rows(found),
        groups={
            f"{m}/{d}": confusion_groups(found.labels[d], found.predicted(m, d))
            for m in found.models
            for d in DOMAINS
        },
        confusions={
            f"{m}/{d}": top_confusions(found.labels[d], found.predicted(m, d))
            for m in found.models
            for d in DOMAINS
        },
    )


def summary_rows(found: Results) -> list[dict]:
    """One line per combination."""
    rows = []
    for d in DOMAINS:
        for m in found.models:
            r = found.metrics[f"{m}/{d}"]
            s, b, c = r["squares"], r["boards"], r["confidence"]
            rows.append(
                dict(
                    domain=d,
                    model=m,
                    accuracy=s["accuracy"],
                    macro_precision=s["macro_precision"],
                    macro_recall=s["macro_recall"],
                    macro_f1=s["macro_f1"],
                    weighted_f1=s["weighted_f1"],
                    loss=r["loss"],
                    occupied_accuracy=s["occupied_accuracy"],
                    empty_accuracy=s["empty_accuracy"],
                    white_accuracy=s["white_accuracy"],
                    black_accuracy=s["black_accuracy"],
                    piece_type_accuracy=s["piece_type_accuracy"],
                    piece_color_accuracy=s["piece_color_accuracy"],
                    occupancy_accuracy=s["occupancy_accuracy"],
                    errors=s["errors"],
                    exact_accuracy=b["exact_accuracy"],
                    one_error=b["one_error"],
                    two_errors=b["two_errors"],
                    three_or_more=b["three_or_more"],
                    all_occupied_correct=b["all_occupied_correct"],
                    mean_errors=b["mean_errors"],
                    median_errors=b["median_errors"],
                    max_errors=b["max_errors"],
                    mean_confidence=c["mean_confidence"],
                    confidence_correct=c["mean_confidence_correct"],
                    confidence_incorrect=c["mean_confidence_incorrect"],
                    mean_margin=c["mean_margin"],
                    mean_entropy=c["mean_entropy"],
                    ece=c["ece"],
                    occupied_ece=c["occupied_ece"],
                    brier=c["brier"],
                    **{
                        f"errors_at_{round(100 * t)}": h["errors"]
                        for t, h in zip(THRESHOLDS, c["high_confidence"], strict=True)
                    },
                )
            )
    return rows
