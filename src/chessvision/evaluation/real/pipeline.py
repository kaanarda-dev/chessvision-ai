"""Classifier-only and end-to-end measurement with a frozen reference."""

from datetime import datetime
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES, category
from chessvision.dataset.models import Recipe
from chessvision.dataset.piece_assets import STYLES, scaled
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import DetectionConfig, iou

from ..metrics import board_metrics, confidence_metrics, evaluate, square_metrics
from .annotation import (
    AMBIGUOUS,
    START,
    board_labels,
    board_squares,
    complete,
    open_reference,
    reference_squares,
    visible,
)
from .importer import read_image

PRIMARY = ("valid_2d", "unusual_2d")
SETS = ("reference", "automatic", "control", "pieces", "backgrounds")
RULES = dict(
    primary_metric="occupied_accuracy on full boards",
    classifier_only="frozen reference boxes, cropped edges filled by replication",
    end_to_end="automatic boxes only, a missed board counts as 64 wrong squares",
    control="training piece styles pasted on the empty squares of every real theme",
    previews="valid and unusual 2D previews are primary, cropped ones are separate",
    backgrounds="pixel duplicates are counted once",
    limits=(
        "Fifteen boards show one starting position. Squares are not independent. "
        "No model, threshold or detector setting is chosen from this."
    ),
)
# Fixed before the first prediction. Luma is measured on two clean squares.
DARK, LOW, HIGH = 100, 40, 100


def class_ids(row: dict) -> np.ndarray:
    """Class IDs, with -1 for squares nobody could identify."""
    return np.array(
        [-1 if k == AMBIGUOUS else category(k).id for k in row["labels"]], np.int64
    )


def detect(image: np.ndarray, row: dict) -> dict:
    """Run the unchanged detector on the untouched screenshot."""
    found = BoardDetector(DetectionConfig()).detect(image)
    box = found.bounding_box
    result = dict(
        id=row["id"],
        detected=found.detected,
        box=[int(v) for v in box] if box else None,
        score=float(found.confidence_score),
        method=found.detection_method,
        scores={k: float(v) for k, v in found.diagnostic_scores.items()},
        reason=found.rejection_reason,
        elapsed_ms=float(found.detection_time_ms),
    )
    if box:
        result.update(geometry(result["box"], row))
    return result


def _squares(box, n: int) -> list[tuple]:
    x, y, w, h = box
    xs = [x + round(i * w / n) for i in range(n + 1)]
    ys = [y + round(i * h / n) for i in range(n + 1)]
    return [
        (xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])
        for r in range(n)
        for c in range(n)
    ]


def geometry(box, row: dict) -> dict:
    """Compare a detected box with the visible board and the true squares."""
    target = visible(row["box"], row["width"], row["height"])
    x, y, w, h = box
    u, v, s, t = target
    corners = [
        float(np.hypot(a, b))
        for a in (x - u, x + w - u - s)
        for b in (y - v, y + h - v - t)
    ]
    aligned = [
        iou(a, b)
        for a, b in zip(
            _squares(box, row["cells"]), _squares(row["box"], row["cells"]), strict=True
        )
    ]
    return dict(
        box_iou=iou(tuple(box), tuple(target)),
        mean_corner_error=float(np.mean(corners)),
        max_corner_error=max(corners),
        mean_square_iou=float(np.mean(aligned)),
        min_square_iou=float(min(aligned)),
    )


def control_boards(root: Path, records: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Known drawings on real surfaces. Only the piece artwork is different.

    Empty ranks of one screenshot per theme supply every square, so scale,
    crop, texture and resizing stay those of the real screenshot.
    """
    images, rows, seen = [], [], set()
    labels = board_labels(START, "white")
    for row in (r for r in records if r["cells"] == 8):
        if row["theme_id"] in seen or row["orientation"] != "white":
            continue
        if any(k != "empty" for k in row["labels"][16:48]):
            continue
        seen.add(row["theme_id"])
        image, box = complete(read_image(root / row["path"]), row["box"])
        cells = _squares(box, 8)
        for style in STYLES:
            out = image.copy()
            for i, (x, y, w, h) in enumerate(cells):
                a, b, c, d = cells[(2 + i // 8 % 4) * 8 + i % 8]
                if (c, d) != (w, h):
                    raise ValueError(f"{row['id']}: squares differ in size")
                tile = image[b : b + d, a : a + c].copy()
                if labels[i] != "empty":
                    size = round(
                        min(w, h) * Recipe("garden", style, 512, "white").scale
                    )
                    sprite = scaled(category(labels[i]).symbol, style, size)
                    p, q = (w - size) // 2, (h - size) // 2
                    part = tile[q : q + size, p : p + size]
                    rest = 255 - sprite[:, :, 3:4].astype(np.uint16)
                    part[:] = sprite[:, :, :3] + (part * rest // 255).astype(np.uint8)
                out[y : y + h, x : x + w] = tile
            images.append(board_squares(out, box, "white"))
            rows.append(
                dict(
                    id=f"control_{row['theme_id']}_{style}",
                    source=row["id"],
                    theme_id=row["theme_id"],
                    style_id=style,
                    labels=labels,
                )
            )
    return np.array(images), rows


def background_facts(root: Path, records: list[dict]) -> dict[str, dict]:
    """Brightness tags and duplicates from pixels only."""
    facts, earlier = {}, {}
    for row in (r for r in records if r["kind"] == "backgrounds"):
        squares = reference_squares(root, row).astype(np.float64)
        luma = squares @ np.array((0.299, 0.587, 0.114))
        light, dark = float(luma[4].mean()), float(luma[5].mean())
        difference = abs(light - dark)
        # The left strip holds coordinates and is ignored.
        body = squares[:, :, 14:]
        near = min(
            ((float(np.abs(body - other).mean()), k) for k, other in earlier.items()),
            default=(None, None),
        )
        same_file = [
            r["id"]
            for r in records
            if r["sha256"] == row["sha256"] and r["id"] < row["id"]
        ]
        facts[row["id"]] = dict(
            luma=[light, dark],
            brightness="dark" if (light + dark) / 2 < DARK else "bright",
            contrast=(
                "low" if difference < LOW else "high" if difference > HIGH else "medium"
            ),
            nearest=near[1],
            nearest_difference=near[0],
            same_file_as=same_file[0] if same_file else None,
            duplicate_of=(near[1] if near[0] is not None and near[0] < 0.5 else None),
        )
        earlier[row["id"]] = body
    return facts


def flat_metrics(labels, probabilities, losses) -> dict:
    """Metrics of any set of squares. Ambiguous squares never enter."""
    labels = np.asarray(labels).ravel()
    known = labels >= 0
    y = labels[known]
    p = np.asarray(probabilities).reshape(-1, 13)[known]
    present = sorted(set(y.tolist()))
    return dict(
        loss=float(np.asarray(losses).ravel()[known].mean()),
        squares=square_metrics(y, p.argmax(1)),
        confidence=confidence_metrics(y, p),
        excluded_squares=int((~known).sum()),
        missing_classes=[c.name for c in CLASSES if c.id not in present],
    )


def end_to_end(labels, predicted, detected) -> dict:
    """Missed boards keep -1 as prediction, so all their squares are wrong."""
    labels = np.asarray(labels)
    full = np.full(labels.shape, -1, np.int64)
    detected = np.asarray(detected, bool)
    full[detected] = predicted
    right, occupied = full == labels, labels > 0
    boards = board_metrics(labels, full)
    return dict(
        boards=len(labels),
        detected=int(detected.sum()),
        detection_rate=float(detected.mean()),
        accuracy=float(right.mean()),
        occupied_accuracy=float(right[occupied].mean()),
        empty_accuracy=float(right[~occupied].mean()),
        exact=boards["exact"],
        exact_accuracy=boards["exact_accuracy"],
        mean_errors=boards["mean_errors"],
        max_errors=boards["max_errors"],
    )


def attribution(labels, reference, automatic, detected) -> dict:
    """Which stage changed each square. Counts cover all full boards."""
    labels = np.asarray(labels)
    detected = np.asarray(detected, bool)
    y = labels[detected]
    a = np.asarray(reference)[detected] == y
    b = np.asarray(automatic) == y

    def count(mask):
        return dict(all=int(mask.sum()), occupied=int((mask & (y > 0)).sum()))

    missed = labels[~detected]
    return dict(
        both_correct=count(a & b),
        classifier=count(~a & ~b),
        localization=count(a & ~b),
        only_automatic_correct=count(~a & b),
        missed_boards=dict(all=int(missed.size), occupied=int((missed > 0).sum())),
    )


def background_metrics(probabilities, keep) -> dict:
    """Empty squares only. Every nonempty answer is an invented piece."""
    p = np.asarray(probabilities)[keep].reshape(-1, 13)
    z, top = p.argmax(1), p.max(1)
    wrong = z > 0
    return dict(
        squares=len(z),
        empty_recall=float((~wrong).mean()),
        false_occupancy_rate=float(wrong.mean()),
        false_pieces={
            c.name: int((z == c.id).sum()) for c in CLASSES[1:] if (z == c.id).any()
        },
        mean_confidence=float(top.mean()),
        min_empty_probability=float(p[:, 0].min()),
        false_mean_confidence=float(top[wrong].mean()) if wrong.any() else None,
        false_above_90=int((wrong & (top >= 0.9)).sum()),
    )


def measure(records, detections, facts, arrays, labels) -> dict:
    """All metrics of one model. arrays[name] = (probabilities, losses)."""
    hit = np.array([d["detected"] for d in detections])
    y = labels["reference"]
    p, losses = arrays["reference"]
    q = arrays["automatic"][0]
    result = dict(
        reference=evaluate(y, p, losses),
        automatic=(evaluate(y[hit], *arrays["automatic"]) if hit.any() else None),
        end_to_end=end_to_end(y, q.argmax(-1), hit),
        attribution=attribution(y, p.argmax(-1), q.argmax(-1), hit),
        # The classifier on exactly those boards that were found.
        reference_on_detected=(
            evaluate(y[hit], p[hit], losses[hit]) if hit.any() else None
        ),
    )
    if len(labels["control"]):
        result["control"] = evaluate(labels["control"], *arrays["control"])
    previews = [
        r for r in records if r["kind"] == "pieces" and r["status"] == "accepted"
    ]
    if previews:
        kinds = np.array([r["category"] for r in previews])
        for name, chosen in (
            ("pieces", np.isin(kinds, PRIMARY)),
            *((f"pieces_{k}", kinds == k) for k in (*PRIMARY, "cropped")),
        ):
            if chosen.any():
                a, b = arrays["pieces"]
                result[name] = flat_metrics(
                    labels["pieces"][chosen], a[chosen], b[chosen]
                )
    plain = [
        r["id"]
        for r in records
        if r["kind"] == "backgrounds" and r["status"] == "accepted"
    ]
    if plain:
        unique = np.array([facts[i]["duplicate_of"] is None for i in plain])
        result["backgrounds"] = background_metrics(arrays["backgrounds"][0], unique)
        result["backgrounds_all_files"] = background_metrics(
            arrays["backgrounds"][0], np.ones(len(plain), bool)
        )
    return result


def result_folder(output: Path, root: Path, run: Path, keys) -> Path:
    planned = io.read(run / "run.json")["planned"]
    suffix = "" if list(keys) == planned else "_" + "".join(keys)
    return output / "results" / f"{root.name}__{run.name}{suffix}"


def run(
    root: Path,
    training_run: Path,
    keys,
    output: Path,
    *,
    device="auto",
    batch_size=512,
    show=print,
) -> tuple[Path, bool]:
    """Measure once per reference and training run."""
    from chessvision.ml.core.device import environment
    from chessvision.ml.generalization import (
        predict,
        probabilities,
        select_device,
        verify,
    )
    from chessvision.ml.training.experiment import software

    folder = result_folder(output, root, training_run, keys)
    if (folder / "complete.json").is_file():
        return folder, False
    frozen, records = open_reference(root)
    accepted = [r for r in records if r["status"] == "accepted"]
    boards = [r for r in accepted if r["kind"] == "boards"]
    if not boards:
        raise ValueError("No accepted full board")
    target = select_device(device).device
    # Every checkpoint is checked before the first prediction.
    models = {key: verify(training_run, key, target) for key in keys}
    io.write(
        folder / "protocol.json",
        dict(
            created=datetime.now().isoformat(timespec="seconds"),
            dataset=frozen["version"],
            dataset_path=str(root),
            reference=frozen,
            training_run=training_run.name,
            models={k: m.record for k, m in models.items()},
            rules=RULES,
            batch_size=batch_size,
            device=str(target),
            software=software(),
            environment=environment(),
        ),
    )
    facts = background_facts(root, accepted)
    detections, automatic = [], []
    for row in boards:
        image = read_image(root / row["path"])
        found = detect(image, row)
        detections.append(found)
        if found["detected"]:
            automatic.append(board_squares(image, found["box"], row["orientation"]))
    control, control_rows = control_boards(root, boards)
    group = {
        kind: [r for r in accepted if r["kind"] == kind]
        for kind in ("pieces", "backgrounds")
    }
    empty = np.zeros((0, 64, 64, 64, 3), np.uint8)
    images = dict(
        reference=np.array([reference_squares(root, r) for r in boards]),
        automatic=np.array(automatic) if automatic else empty,
        control=control if len(control) else empty,
        **{
            k: np.array([reference_squares(root, r) for r in v])
            for k, v in group.items()
        },
    )
    hit = [b for b, d in zip(boards, detections, strict=True) if d["detected"]]
    members = dict(reference=boards, automatic=hit, control=control_rows, **group)
    labels = {
        k: np.array([class_ids(r) for r in v]).reshape(len(v), -1)
        for k, v in members.items()
    }
    io.write(folder / "detections.json", detections)
    io.write(folder / "backgrounds.json", facts)
    io.write(folder / "control.json", control_rows)
    metrics = {}
    for key, found in models.items():
        arrays = {}
        for name in SETS:
            count = len(images[name])
            if not count:
                n = 64 if name in ("automatic", "control") else 9
                arrays[name] = (np.zeros((0, n, 13)), np.zeros((0, n)))
                continue
            logits = predict(found, images[name], target, batch_size)
            arrays[name] = probabilities(logits, np.maximum(labels[name], 0))
            np.savez_compressed(
                folder / f"{key}_{name}.npz",
                logits=logits,
                labels=labels[name],
                ids=np.array([r["id"] for r in members[name]]),
            )
        metrics[key] = measure(accepted, detections, facts, arrays, labels)
        m = metrics[key]
        show(
            f"{key}: referans kutu dolu kare "
            f"{m['reference']['squares']['occupied_accuracy']:.4f}, uçtan uca "
            f"{m['end_to_end']['occupied_accuracy']:.4f}"
        )
    io.write(folder / "metrics.json", metrics)
    # Written last: its presence means that everything is complete.
    io.write(
        folder / "complete.json",
        dict(finished=datetime.now().isoformat(timespec="seconds"), models=list(keys)),
    )
    return folder, True
