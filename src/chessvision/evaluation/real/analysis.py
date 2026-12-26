"""Breakdowns of stored real-world results. No inference happens here."""

from collections import Counter
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES

from ..analysis import confusion_groups
from ..metrics import color, piece_type
from .annotation import digest, load
from .pipeline import PRIMARY, SETS


class RealResults:
    def __init__(self, folder: Path):
        if not (folder / "complete.json").is_file():
            raise ValueError(f"No completed evaluation in {folder}")
        self.folder = folder
        self.protocol = io.read(folder / "protocol.json")
        self.metrics = io.read(folder / "metrics.json")
        self.models = list(self.protocol["models"])
        self.root = Path(self.protocol["dataset_path"])
        if digest(self.root) != self.protocol["reference"]["signature"]:
            raise ValueError("The reference changed after this measurement")
        self.records = {r["id"]: r for r in load(self.root)}
        self.detections = {d["id"]: d for d in io.read(folder / "detections.json")}
        self.backgrounds = io.read(folder / "backgrounds.json")
        control = {r["id"]: r for r in io.read(folder / "control.json")}
        self.rows, self.labels, self.probabilities = {}, {}, {}
        for name in SETS:
            for m in self.models:
                path = folder / f"{m}_{name}.npz"
                if not path.is_file():
                    self.rows[name] = []
                    continue
                with np.load(path) as data:
                    source = control if name == "control" else self.records
                    self.rows[name] = [source[i] for i in data["ids"].tolist()]
                    self.labels[name] = data["labels"]
                    logits = data["logits"].astype(np.float64)
                logits -= logits.max(-1, keepdims=True)
                p = np.exp(logits)
                self.probabilities[m, name] = p / p.sum(-1, keepdims=True)

    def index(self, name: str, identifier: str) -> int | None:
        ids = [r["id"] for r in self.rows[name]]
        return ids.index(identifier) if identifier in ids else None

    def one(self, model: str, name: str, identifier: str):
        """(labels, probabilities) of one image, or None if it was not measured."""
        i = self.index(name, identifier)
        if i is None:
            return None
        return self.labels[name][i], self.probabilities[model, name][i]


def _part(y, p) -> dict:
    z, top = p.argmax(-1), p.max(-1)
    known = y >= 0
    pieces = y > 0
    wrong = (z != y) & known

    def share(mask, values):
        return float(values[mask].mean()) if mask.any() else None

    return dict(
        squares=int(known.sum()),
        occupied=int(pieces.sum()),
        errors=int(wrong.sum()),
        occupied_errors=int((wrong & pieces).sum()),
        false_occupied=int((wrong & (y == 0)).sum()),
        occupied_accuracy=share(pieces, ~wrong),
        empty_accuracy=share(y == 0, ~wrong),
        type_accuracy=share(pieces, piece_type(z) == piece_type(y)),
        color_accuracy=share(pieces, color(z) == color(y)),
        mean_confidence=share(known, top),
        errors_at_90=int((wrong & (top >= 0.9)).sum()),
    )


def board_rows(found: RealResults) -> list[dict]:
    """One line per board and model, classifier-only next to end-to-end."""
    rows = []
    for m in found.models:
        for r in found.rows["reference"]:
            a = _part(*found.one(m, "reference", r["id"]))
            auto = found.one(m, "automatic", r["id"])
            d = found.detections[r["id"]]
            rows.append(
                dict(
                    model=m,
                    id=r["id"],
                    group=r["group"],
                    style=r["style_id"],
                    theme=r["theme_id"],
                    **a,
                    detected=int(d["detected"]),
                    reason=d["reason"] or "",
                    box_iou=d.get("box_iou"),
                    max_corner_error=d.get("max_corner_error"),
                    min_square_iou=d.get("min_square_iou"),
                    automatic_errors=_part(*auto)["errors"] if auto else 64,
                    automatic_occupied_accuracy=(
                        _part(*auto)["occupied_accuracy"] if auto else 0.0
                    ),
                )
            )
    return rows


def group_rows(found: RealResults, name: str, field: str) -> list[dict]:
    """field is style_id, theme_id, group or category of one image set."""
    rows = []
    values = np.array([r[field] for r in found.rows[name]])
    for m in found.models:
        for value in sorted(set(values.tolist())):
            own = values == value
            y, p = found.labels[name][own], found.probabilities[m, name][own]
            rows.append(
                dict(
                    model=m, set=name, value=value, images=int(own.sum()), **_part(y, p)
                )
            )
    return rows


def preview_rows(found: RealResults) -> list[dict]:
    """One line per preview. The same design family may appear repeatedly."""
    return [
        dict(
            model=m,
            id=r["id"],
            family=r["group"],
            category=r["category"],
            primary=int(r["category"] in PRIMARY),
            **_part(*found.one(m, "pieces", r["id"])),
        )
        for m in found.models
        for r in found.rows["pieces"]
    ]


def background_rows(found: RealResults) -> list[dict]:
    rows = []
    for m in found.models:
        for r in found.rows["backgrounds"]:
            y, p = found.one(m, "backgrounds", r["id"])
            z, facts = p.argmax(-1), found.backgrounds[r["id"]]
            names = Counter(CLASSES[c].name for c in z if c)
            rows.append(
                dict(
                    model=m,
                    id=r["id"],
                    category=r["category"],
                    brightness=facts["brightness"],
                    contrast=facts["contrast"],
                    duplicate_of=facts["duplicate_of"] or "",
                    squares=9,
                    false_occupied=int((z > 0).sum()),
                    predictions=" ".join(f"{k}:{v}" for k, v in sorted(names.items())),
                    min_empty_probability=float(p[:, 0].min()),
                    mean_confidence=float(p.max(-1).mean()),
                )
            )
    return rows


def background_groups(found: RealResults) -> list[dict]:
    """False occupancy by material, brightness and contrast without duplicates."""
    rows = []
    items = [r for r in background_rows(found) if not r["duplicate_of"]]
    for m in found.models:
        for field in ("category", "brightness", "contrast"):
            for value in sorted({r[field] for r in items}):
                own = [r for r in items if r["model"] == m and r[field] == value]
                bad = sum(r["false_occupied"] for r in own)
                rows.append(
                    dict(
                        model=m,
                        field=field,
                        value=value,
                        themes=len(own),
                        themes_with_errors=sum(r["false_occupied"] > 0 for r in own),
                        false_occupied=bad,
                        rate=bad / (9 * len(own)),
                    )
                )
    return rows


def error_items(found: RealResults, model: str, name: str) -> list[dict]:
    rows = []
    y, p = found.labels[name], found.probabilities[model, name]
    z = p.argmax(-1)
    for i, j in np.argwhere((z != y) & (y >= 0)):
        r = found.rows[name][i]
        order = np.argsort(-p[i, j], kind="stable")
        rows.append(
            dict(
                model=model,
                set=name,
                id=r["id"],
                index=int(j),
                style=r["style_id"],
                theme=r["theme_id"],
                true=CLASSES[y[i, j]].name,
                predicted=CLASSES[z[i, j]].name,
                confidence=float(p[i, j, order[0]]),
                second=CLASSES[order[1]].name,
                second_confidence=float(p[i, j, order[1]]),
                true_probability=float(p[i, j, y[i, j]]),
            )
        )
    return sorted(rows, key=lambda r: -r["confidence"])


def class_rows(found: RealResults) -> list[dict]:
    return [
        dict(model=m, set=name, **c)
        for m in found.models
        for name in ("reference", "automatic", "control", "pieces")
        if found.metrics[m].get(name)
        for c in found.metrics[m][name]["squares"]["classes"]
        if c["support"]
    ]


def confusions(found: RealResults, model: str, name: str, limit=10) -> list[tuple]:
    counts = Counter(
        (r["true"], r["predicted"]) for r in error_items(found, model, name)
    )
    return [(*k, v) for k, v in counts.most_common(limit)]


def compare(found: RealResults) -> dict:
    families = {
        m: {
            name: confusion_groups(
                found.labels[name][found.labels[name] >= 0],
                found.probabilities[m, name].argmax(-1)[found.labels[name] >= 0],
            )
            for name in ("reference", "pieces")
            if found.rows[name]
        }
        for m in found.models
    }
    return dict(
        boards=board_rows(found),
        styles=group_rows(found, "reference", "style_id"),
        themes=group_rows(found, "reference", "theme_id"),
        groups=group_rows(found, "reference", "group"),
        control_themes=group_rows(found, "control", "theme_id"),
        control_styles=group_rows(found, "control", "style_id"),
        previews=preview_rows(found),
        preview_families=group_rows(found, "pieces", "group"),
        backgrounds=background_rows(found),
        background_groups=background_groups(found),
        classes=class_rows(found),
        confusion_families=families,
        top_confusions={
            m: {
                name: confusions(found, m, name)
                for name in ("reference", "pieces")
                if found.rows[name]
            }
            for m in found.models
        },
    )
