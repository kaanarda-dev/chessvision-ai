"""The single measurement of the reserved boards with frozen methods."""

from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from chessvision.augmentation.loader import Normalizer
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import DetectionConfig
from chessvision.evaluation.metrics import board_metrics, evaluate, square_metrics
from chessvision.evaluation.real.annotation import board_squares
from chessvision.evaluation.real.importer import read_image
from chessvision.specialist.coverage import coordinates
from chessvision.specialist.matching import Matcher, template_fingerprint
from chessvision.specialist.training_data import SpecialistData

from . import selection as chosen
from .protocol import LEDGER, STRATEGIES, digest, file_sha256, load

KINGS = (6, 12)
FOLDER = "final"


def networks(run: Path, protocol: dict, selection: dict, names, device) -> dict:
    """Frozen checkpoints in evaluation mode, each with its own normalization."""
    from ..core.checkpoints import load_checkpoint
    from ..generalization import Verified
    from ..training.experiment import state_fingerprint
    from .training import general_model

    found = {}
    for name in names:
        if name == "model_c":
            found[name] = general_model(protocol, device)
            continue
        frozen, path = selection["checkpoints"][name], run / "runs" / name / "best.pt"
        if file_sha256(path) != frozen["file_sha256"]:
            raise ValueError(f"{name}: the checkpoint file changed")
        strategy = next(s for s in STRATEGIES if name.startswith(f"{s}_seed"))
        normal = protocol["strategies"][strategy]["normalization"]
        saved = load_checkpoint(
            path,
            device,
            kind="trained",
            dataset=protocol["dataset"],
            normalization=normal,
        )
        fingerprint = state_fingerprint(saved.model.state_dict())
        if fingerprint != frozen["model_fingerprint"]:
            raise ValueError(f"{name}: weights are not the selected model")
        found[name] = Verified(
            name,
            saved.model,
            Normalizer(normal["mean"], normal["std"]),
            fingerprint,
            dict(seed=saved.config.experiment.seed, epoch=saved.data["epoch"]),
        )
    return found


def matchers(protocol: dict, selection: dict) -> dict[str, Matcher]:
    """All training squares, and as a second variant only the real ones."""
    data = SpecialistData(Path(protocol["export"]), "train")
    squares, labels = chosen.arrays(data)
    frozen = selection["template"]
    if template_fingerprint(squares, labels) != frozen["fingerprint"]:
        raise ValueError("The templates differ from the frozen selection")
    real = np.array([not r["rendered"] for r in data.rows])
    return dict(
        template=Matcher(squares, labels, frozen["method"]),
        template_real=Matcher(squares[real], labels[real], frozen["method"]),
    )


def _claim(run: Path, protocol: dict, selection: dict) -> None:
    """Record the access before the first reserved pixel is read."""
    path, key = run.parent / LEDGER, protocol["dataset"]["fingerprint"]
    ledger = io.read(path) if path.is_file() else {}
    entry = dict(run=run.name, selection=selection["fingerprint"])
    if key in ledger:
        if {k: ledger[key][k] for k in entry} != entry:
            raise ValueError(
                f"The final boards were already opened by {ledger[key]['run']}"
            )
        ledger[key]["attempts"] += 1  # Only after a crash without a result.
    else:
        opened = datetime.now().isoformat(timespec="seconds")
        ledger[key] = entry | dict(opened=opened, attempts=1)
    io.write(path, ledger)


def details(labels: np.ndarray, found: np.ndarray, rows: list[dict]) -> dict:
    """Errors that matter for a complete position, with board and square."""
    wrong = labels != found
    kings = np.isin(labels, KINGS)
    errors = [
        dict(
            board=rows[b]["id"],
            square=coordinates(rows[b]["orientation"])[i],
            truth=CLASSES[labels[b, i]].name,
            predicted=CLASSES[found[b, i]].name if found[b, i] >= 0 else "no board",
        )
        for b, i in zip(*np.nonzero(wrong), strict=True)
    ]
    return dict(
        king_errors=int((wrong & kings).sum()),
        kings=int(kings.sum()),
        false_kings=int((np.isin(found, KINGS) & wrong).sum()),
        false_occupied=int(((labels == 0) & (found > 0)).sum()),
        missed_occupied=int(((labels > 0) & (found == 0)).sum()),
        per_board=[
            dict(
                board=r["id"],
                category=r["category"],
                orientation=r["orientation"],
                errors=int(wrong[b].sum()),
                occupied_errors=int((wrong[b] & (labels[b] > 0)).sum()),
                empty_errors=int((wrong[b] & (labels[b] == 0)).sum()),
            )
            for b, r in enumerate(rows)
        ],
        errors=errors,
    )


def score(labels, found, rows) -> dict:
    return dict(
        squares=square_metrics(labels, found),
        boards=board_metrics(labels, found),
        **details(labels, found, rows),
    )


def _automatic(labels, found, detected, rows) -> dict:
    """Complete pipeline. A missed board counts as 64 wrong squares."""
    full = np.where(detected[:, None], found, -1)
    wrong, pieces = full != labels, labels > 0
    return dict(
        detected=int(detected.sum()),
        boards=len(rows),
        square_accuracy=float((~wrong).mean()),
        occupied_accuracy=float((~wrong)[pieces].mean()),
        empty_accuracy=float((~wrong)[~pieces].mean()),
        exact=int((~wrong.any(1)).sum()),
        **details(labels, full, rows),
    )


def _iou(a, b) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / (a[2] * a[3] + b[2] * b[3] - both)


def reserved_boards(protocol: dict) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Board records, squares in visual order and labels."""
    folder = Path(protocol["export"])
    data = SpecialistData(folder, "test", final_evaluation=True)
    frozen = protocol["final_partition"]
    if (
        digest([[r["sample_id"], r["fingerprint"]] for r in data.rows])
        != frozen["fingerprint"]
    ):
        raise ValueError("The final boards differ from the frozen protocol")
    place = {(r["board_id"], r["square"]): i for i, r in enumerate(data.rows)}
    rows = [
        r for r in io.rows(folder / "manifests/boards.jsonl") if r["split"] == "test"
    ]
    if sorted(r["id"] for r in rows) != frozen["boards"]:
        raise ValueError("The final board list differs from the frozen protocol")
    index = np.array(
        [[place[r["id"], s] for s in coordinates(r["orientation"])] for r in rows]
    )
    squares, labels = chosen.arrays(data)
    return rows, squares[index], labels[index]


def detect_boards(store_root: Path, rows) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """The unchanged detector on the complete stored screenshots."""
    detector = BoardDetector(DetectionConfig())
    squares = np.zeros((len(rows), 64, 64, 64, 3), np.uint8)
    detected, records = np.zeros(len(rows), bool), []
    for b, r in enumerate(rows):
        image = read_image(store_root / r["raw_path"])
        start = perf_counter()
        result = detector.detect(image)
        elapsed, box, reason = (
            1000 * (perf_counter() - start),
            result.bounding_box,
            result.rejection_reason,
        )
        if box is not None:
            try:
                squares[b] = board_squares(image, box, r["orientation"])
                detected[b] = True
            except ValueError as exc:
                reason = str(exc)
        records.append(
            dict(
                board=r["id"],
                detected=bool(detected[b]),
                box=None if box is None else [int(v) for v in box],
                verified_box=r["box"],
                iou=None if box is None else _iou(box, r["box"]),
                max_edge_error=None
                if box is None
                else max(
                    abs(box[0] - r["box"][0]),
                    abs(box[1] - r["box"][1]),
                    abs(box[0] + box[2] - r["box"][0] - r["box"][2]),
                    abs(box[1] + box[3] - r["box"][1] - r["box"][3]),
                ),
                reason=None if detected[b] else str(reason),
                milliseconds=elapsed,
            )
        )
    return squares, detected, records


def measure(run: Path, store_root: Path, *, device="auto") -> tuple[dict, bool]:
    """Measure once. A stored result is returned and the boards stay closed."""
    from .. import generalization as ml

    protocol, selection = load(run), chosen.read(run)
    folder = run / FOLDER
    if (folder / "results.json").is_file():
        return cached(run), False
    # Everything frozen is verified first, so a broken file cannot use up the
    # single access to the reserved boards.
    target = ml.select_device(device).device
    names = [n for n in protocol["final_methods"] if not n.startswith("template")]
    models = networks(run, protocol, selection, names, target)
    templates = matchers(protocol, selection)
    _claim(run, protocol, selection)
    rows, squares, labels = reserved_boards(protocol)
    automatic, detected, detections = detect_boards(store_root, rows)
    methods, stored = {}, dict(labels=labels, squares=squares, detected=detected)
    for name in protocol["final_methods"]:
        if name in models:
            logits = ml.predict(models[name], squares, target)
            p, losses = ml.probabilities(logits, labels)
            found = p.argmax(-1)
            found_auto = ml.predict(models[name], automatic, target).argmax(-1)
            full = evaluate(labels, p, losses)
            entry = score(labels, found, rows) | {
                k: full[k] for k in ("loss", "occupied_loss", "confidence")
            }
            stored[f"{name}_probabilities"] = p.astype(np.float32)
        else:
            flat = squares.reshape(-1, 64, 64, 3)
            ids, best, margin = templates[name].decide(flat)
            found = ids.reshape(labels.shape)
            found_auto = (
                templates[name]
                .predict(automatic.reshape(-1, 64, 64, 3))
                .reshape(labels.shape)
            )
            entry = score(labels, found, rows)
            stored[f"{name}_cost"] = best.reshape(labels.shape)
            stored[f"{name}_margin"] = margin.reshape(labels.shape)
        entry["automatic"] = _automatic(labels, found_auto, detected, rows)
        methods[name] = entry
        stored[f"{name}_ids"] = found
        stored[f"{name}_automatic"] = np.where(detected[:, None], found_auto, -1)
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "predictions.npz", **stored)
    for r in rows:
        x, y, w, h = r["box"]
        image = read_image(store_root / r["raw_path"])[y : y + h, x : x + w]
        io.save_image(folder / "boards" / f"{r['id']}.png", image)
    result = dict(
        measured=datetime.now().isoformat(timespec="seconds"),
        run=run.name,
        protocol=protocol["fingerprint"],
        selection=selection["fingerprint"],
        dataset=protocol["dataset"],
        device=str(target),
        primary=selection["primary"],
        representatives={
            s: v["representative"] for s, v in selection["strategies"].items()
        },
        boards=[
            {
                k: r[k]
                for k in ("id", "category", "orientation", "board_size", "highlighted")
            }
            for r in rows
        ],
        squares=int(labels.size),
        occupied=int((labels > 0).sum()),
        detections=detections,
        methods=methods,
        predictions_sha256=file_sha256(folder / "predictions.npz"),
    )
    io.write(folder / "results.json", result)
    return result, True


def cached(run: Path) -> dict:
    """Stored results, checked against the frozen selection."""
    path = run / FOLDER / "results.json"
    if not path.is_file():
        raise ValueError("The final measurement has not run yet")
    result = io.read(path)
    if result["selection"] != chosen.read(run)["fingerprint"]:
        raise ValueError("The stored results belong to a different selection")
    if result["predictions_sha256"] != file_sha256(run / FOLDER / "predictions.npz"):
        raise ValueError("The stored predictions were changed")
    return result
