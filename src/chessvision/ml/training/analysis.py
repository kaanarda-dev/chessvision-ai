"""Validation predictions, error groups and cross-experiment checks."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES, category

from .experiment import EXPERIMENTS, read_status
from .metrics import GROUPS, N, selection_key

NAMES = [c.name for c in CLASSES]


def prediction_rows(source, order, out) -> list[dict]:
    """One row per validation square, in evaluation order."""
    p = out["logits"].double().softmax(1).numpy()
    rows = []
    for j, i in enumerate(order):
        r = source.rows[int(i)]
        first, second = (int(c) for c in np.argsort(-p[j], kind="stable")[:2])
        if r["class_id"] != int(out["labels"][j]):
            raise ValueError("Predictions are not aligned with the manifest")
        rows.append(
            dict(
                sample_id=r["sample_id"],
                path=r["path"],
                true_id=r["class_id"],
                true=r["class_name"],
                predicted_id=first,
                predicted=NAMES[first],
                correct=int(first == r["class_id"]),
                probability=float(p[j, first]),
                true_probability=float(p[j, r["class_id"]]),
                second=NAMES[second],
                second_probability=float(p[j, second]),
                margin=float(p[j, first] - p[j, second]),
                theme=r["theme"],
                style=r["style"],
                resolution=r["resolution"],
            )
        )
    return rows


def read_predictions(folder: Path) -> list[dict]:
    with (folder / "validation_predictions.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in ("true_id", "predicted_id", "correct", "resolution"):
            r[k] = int(r[k])
        for k in ("probability", "true_probability", "second_probability", "margin"):
            r[k] = float(r[k])
    return rows


def _pair(row, a, b):
    """Same color, one piece type taken for the other."""
    names = {row["true"].partition("_")[2], row["predicted"].partition("_")[2]}
    same = row["true"].partition("_")[0] == row["predicted"].partition("_")[0]
    return same and names == {a, b}


def error_groups(rows: list[dict]) -> dict[str, list[dict]]:
    """Galleries requested in advance. Empty groups are dropped by the caller."""
    wrong = [r for r in rows if not r["correct"]]
    right = [r for r in rows if r["correct"]]

    def side(name):
        return name.partition("_")[0]

    return dict(
        incorrect=sorted(wrong, key=lambda r: -r["probability"]),
        high_confidence_incorrect=sorted(
            (r for r in wrong if r["probability"] >= 0.9),
            key=lambda r: -r["probability"],
        ),
        low_confidence_correct=sorted(
            (r for r in right if r["probability"] < 0.7), key=lambda r: r["margin"]
        ),
        white_black=[
            r
            for r in wrong
            if {side(r["true"]), side(r["predicted"])} == {"white", "black"}
        ],
        bishop_pawn=[r for r in wrong if _pair(r, "bishop", "pawn")],
        king_queen=[r for r in wrong if _pair(r, "king", "queen")],
        empty_occupied=[r for r in wrong if 0 in (r["true_id"], r["predicted_id"])],
    )


def breakdown(rows: list[dict], key: str) -> list[dict]:
    """Error counts by theme or style. Style of an empty square is not visible."""
    groups = defaultdict(list)
    for r in rows:
        if key == "style" and not r["true_id"]:
            continue
        groups[r[key]].append(r)
    return [
        dict(
            value=value,
            samples=len(items),
            errors=sum(not r["correct"] for r in items),
            accuracy=sum(r["correct"] for r in items) / len(items),
        )
        for value, items in sorted(groups.items())
    ]


def rejection_totals(history: list[dict]) -> dict:
    """Sum all epochs per class and per color."""
    keys = tuple(history[0]["rejections"]["0"])
    total = {
        c: {k: sum(row["rejections"][str(c)][k] for row in history) for k in keys}
        for c in range(N)
    }

    def rates(items):
        s = {k: sum(i[k] for i in items) for k in keys}
        return dict(
            s,
            unchanged_pct=100 * s["unchanged"] / s["views"],
            rejected_attempt_pct=100 * s["rejected_attempts"] / s["attempts"],
            fallback_pct=100 * s["fallback"] / s["views"],
        )

    return dict(
        all=rates(total.values()),
        groups={g: rates([total[c] for c in ids]) for g, ids in GROUPS.items()},
        classes={NAMES[c]: rates([v]) for c, v in total.items()},
    )


def rejection_correlation(totals: dict, scores: dict) -> dict:
    """Pearson r over 13 classes. Exploratory, and undefined without variation."""
    x = np.array([totals["classes"][n]["rejected_attempt_pct"] for n in NAMES])
    y = np.array([c["missed"] for c in scores["classes"]], np.float64)
    if x.std() == 0 or y.std() == 0:
        return dict(pearson_r=None, classes=N, reason="No variation in one variable")
    r = float(np.corrcoef(x, y)[0, 1])
    return dict(pearson_r=r, classes=N, reason="Descriptive only, not causal")


def paired_difference(a: list[dict], b: list[dict]) -> dict:
    """Count disagreements on identical squares and an exact two-sided sign test."""
    from math import comb

    other = {r["sample_id"]: r["correct"] for r in b}
    if len(a) != len(b) or any(r["sample_id"] not in other for r in a):
        raise ValueError("Experiments were evaluated on different squares")
    only_a = sum(r["correct"] and not other[r["sample_id"]] for r in a)
    only_b = sum(not r["correct"] and other[r["sample_id"]] for r in a)
    n = only_a + only_b
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return dict(only_first=only_a, only_second=only_b, p_value=min(1.0, 2 * tail))


def collect(run: Path) -> dict:
    """Load completed experiments and prove that their setups match."""
    info = io.read(run / "run.json")
    found = {}
    for key, spec in EXPERIMENTS.items():
        folder = run / spec.folder
        if read_status(folder)["state"] != "completed":
            continue
        history = io.read(folder / "history.json")
        metrics = io.read(folder / "metrics.json")
        rows = read_predictions(folder)
        totals = rejection_totals(history)
        found[key] = dict(
            spec=spec,
            folder=folder,
            history=history,
            metrics=metrics,
            predictions=rows,
            rejections=totals,
            correlation=rejection_correlation(totals, metrics["best"]["validation"]),
            themes=breakdown(rows, "theme"),
            styles=breakdown(rows, "style"),
        )
    if not found:
        raise ValueError("No completed experiment in this run")
    orders = {k: [r["order_sha256"] for r in v["history"]] for k, v in found.items()}
    rates = {k: [r["learning_rate"] for r in v["history"]] for k, v in found.items()}
    first = next(iter(found))
    checks = dict(
        same_sample_order=all(o == orders[first] for o in orders.values()),
        same_learning_rates=all(r == rates[first] for r in rates.values()),
        distinct_epoch_orders=len(set(orders[first])) == len(orders[first]),
        initial_fingerprint=info["initial_fingerprint"],
    )
    if not checks["same_sample_order"] or not checks["same_learning_rates"]:
        raise ValueError("Experiments are not comparable")
    keys = list(found)
    pairs = {
        f"{a}-{b}": paired_difference(found[a]["predictions"], found[b]["predictions"])
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
    }

    def candidate(key):
        best = found[key]["metrics"]["best"]
        return selection_key(found[key]["history"][best["epoch"] - 1])

    return dict(
        info=info,
        experiments=found,
        checks=checks,
        pairs=pairs,
        candidate=max(found, key=candidate),
    )


def comparison_rows(result: dict) -> list[dict]:
    rows = []
    for key, item in result["experiments"].items():
        m, history = item["metrics"], item["history"]
        best, last = m["best"], m["last"]
        at_best = history[best["epoch"] - 1]
        rows.append(
            dict(
                experiment=key,
                augmentation=item["spec"].augmentation,
                best_epoch=best["epoch"],
                train_accuracy_at_best=at_best["train_accuracy"],
                clean_train_accuracy_at_best=best["clean_train_accuracy"],
                final_train_accuracy=history[-1]["train_accuracy"],
                val_accuracy=best["validation"]["accuracy"],
                val_macro_f1=best["validation"]["macro_f1"],
                val_loss=best["validation_loss"],
                val_errors=sum(not r["correct"] for r in item["predictions"]),
                gap_clean=best["clean_train_accuracy"] - best["validation"]["accuracy"],
                final_val_accuracy=last["validation"]["accuracy"],
                final_val_macro_f1=last["validation"]["macro_f1"],
                final_val_loss=last["validation_loss"],
                white_recall=best["validation"]["groups"]["white"]["recall"],
                black_recall=best["validation"]["groups"]["black"]["recall"],
                empty_recall=best["validation"]["groups"]["empty"]["recall"],
                training_seconds=m["training_seconds"],
                peak_vram_mib=m["gpu_peak_mib"],
                early_stop_epoch=m["early_stop_epoch_at_patience_7"],
            )
        )
    return rows


def turkish(name: str) -> str:
    return category(name).turkish
