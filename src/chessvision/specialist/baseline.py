"""Template matching and Model C on reviewed boards. Nothing is trained."""

from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import category
from chessvision.evaluation.metrics import board_metrics, square_metrics

from .export import split_boards
from .store import Store

EDGE = 3


class TemplateMatcher:
    """Nearest reviewed training square with shifts of up to one pixel.

    It sees only pixels. FEN, legality and board position are never used.
    """

    def __init__(self, squares: np.ndarray, labels):
        squares, labels = np.asarray(squares), np.asarray(labels, np.int64)
        if len(squares) == 0 or len(squares) != len(labels):
            raise ValueError("Template matching needs labeled training squares")
        flat = np.column_stack((labels, squares.reshape(len(squares), -1)))
        _, keep = np.unique(flat, axis=0, return_index=True)
        self.labels = labels[np.sort(keep)]
        inner = squares[np.sort(keep)][:, EDGE:-EDGE, EDGE:-EDGE]
        self.templates = inner.reshape(len(inner), -1).astype(np.float32) / 255
        self.power = (self.templates**2).sum(1)

    def distances(self, squares: np.ndarray) -> np.ndarray:
        """Best mean squared difference to every template."""
        best = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                part = squares[
                    :,
                    EDGE + dy : 64 - EDGE + dy,
                    EDGE + dx : 64 - EDGE + dx,
                ]
                x = part.reshape(len(part), -1).astype(np.float32) / 255
                d = (x**2).sum(1)[:, None] + self.power - 2 * x @ self.templates.T
                best = d if best is None else np.minimum(best, d)
        return np.maximum(best, 0) / self.templates.shape[1]

    def predict(self, squares: np.ndarray) -> np.ndarray:
        return self.labels[self.distances(squares).argmin(1)]


def ids(row: dict) -> np.ndarray:
    return np.array([category(k).id for k in row["labels"]], np.int64)


def templates(store: Store, rows: list[dict]) -> TemplateMatcher:
    if any(r["purpose"] != "training" for r in rows):
        raise ValueError("Templates may come from training boards only")
    if not rows:
        raise ValueError("No accepted training board for the templates")
    return TemplateMatcher(
        np.concatenate([store.squares(r) for r in rows]),
        np.concatenate([ids(r) for r in rows]),
    )


def general_model(device="auto", checkpoint=None, key="C"):
    """The unchanged Phase 7 model. PyTorch is imported only here."""
    from chessvision.ml import generalization as ml
    from chessvision.ml.training.experiment import default_experiments

    place = ml.select_device(device).device
    run, _ = ml.locate(checkpoint, default_experiments())
    found = ml.verify(run, key, place)

    def predict(boards):
        logits = ml.predict(found, boards, place)
        p, _ = ml.probabilities(logits, np.zeros(logits.shape[:2], np.int64))
        return p

    return predict, found.record | dict(run=run.name, device=str(place))


def summary(labels: np.ndarray, predicted: np.ndarray) -> dict:
    s, b = square_metrics(labels, predicted), board_metrics(labels, predicted)
    return dict(
        square_accuracy=s["accuracy"],
        occupied_accuracy=s["occupied_accuracy"],
        empty_accuracy=s["empty_accuracy"],
        exact_boards=b["exact"],
        boards=b["boards"],
        errors=s["errors"],
        per_class=[
            {k: c[k] for k in ("class_name", "support", "recall", "precision", "f1")}
            for c in s["classes"]
        ],
    )


def timed(function, boards: np.ndarray, repeats=5) -> tuple[np.ndarray, float]:
    """Predictions of all boards and median milliseconds for one board."""
    result = function(boards)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        function(boards[:1])
        times.append(1000 * (perf_counter() - start))
    return result, float(np.median(times))


def compare(
    store: Store, *, final=False, device="auto", checkpoint=None, model=None
) -> dict:
    """Validation boards by default. The reserved boards need final=True."""
    rows, _, split = split_boards(store)
    part = "test" if final else "validation"
    measured = [r for r in rows if split[r["id"]] == part]
    base = dict(
        created_at=datetime.now().isoformat(timespec="seconds"),
        split=part,
        boards=[r["id"] for r in measured],
    )
    if final and (store.root / "experiments/final_access.json").is_file():
        raise ValueError("The final boards were already measured. See evaluate")
    if not measured:
        return base | dict(status=f"no {part} boards, nothing was measured")
    training = [r for r in rows if split[r["id"]] == "train"]
    matcher = templates(store, training)
    boards = np.stack([store.squares(r) for r in measured])
    labels = np.stack([ids(r) for r in measured])
    found, elapsed = timed(
        lambda b: matcher.predict(b.reshape(-1, 64, 64, 3)).reshape(len(b), 64), boards
    )
    methods = dict(
        template_matching=summary(labels, found)
        | dict(latency_ms_per_board=elapsed, templates=len(matcher.labels))
    )
    predict, record = model or general_model(device, checkpoint)
    p, elapsed = timed(predict, boards)
    methods["general_model_c"] = summary(labels, p.argmax(-1)) | dict(
        latency_ms_per_board=elapsed, model=record
    )
    result = base | dict(status="measured", methods=methods)
    name = f"baseline_{part}_{datetime.now():%Y%m%d_%H%M%S}.json"
    io.write(store.root / "reports" / name, result)
    return result


def diagnose(root: Path, *, device="auto", checkpoint=None, model=None) -> dict:
    """Model C on the 64 reference squares, with a local picture."""
    import cv2

    from chessvision.evaluation.board_view import confidence_board, frames
    from chessvision.evaluation.real.annotation import board_squares
    from chessvision.evaluation.real.importer import read_image
    from chessvision.evaluation.real.views import drawn, letter
    from chessvision.visualization.render import label

    folder = root / "reference"
    if not (folder / "analysis.json").is_file():
        raise ValueError("Run the reference analysis first")
    info = io.read(folder / "analysis.json")
    image = read_image(folder / info["copy"])
    x, y, w, h = info["box"]
    squares = board_squares(image, info["box"], info["orientation"])
    labels = np.array([category(r["label"]).id for r in info["squares"]])
    predict, record = model or general_model(device, checkpoint)
    p = predict(squares[None])[0]
    found, wrong = p.argmax(-1), p.argmax(-1) != labels
    numbers = summary(labels[None], found[None])
    result = dict(
        model=record,
        correct_occupied=int((~wrong & (labels > 0)).sum()),
        occupied=int((labels > 0).sum()),
        correct_empty=int((~wrong & (labels == 0)).sum()),
        empty=int((labels == 0).sum()),
        exact_board=not wrong.any(),
        **{k: numbers[k] for k in ("square_accuracy", "occupied_accuracy")},
        errors=[
            dict(
                square=info["squares"][i]["square"],
                truth=info["squares"][i]["label"],
                predicted=category(int(found[i])).name,
                confidence=round(float(p[i].max()), 4),
                truth_probability=round(float(p[i, labels[i]]), 4),
            )
            for i in np.flatnonzero(wrong)
        ],
        confidence=dict(
            mean_correct=float(p.max(-1)[~wrong].mean()) if (~wrong).any() else None,
            mean_wrong=float(p.max(-1)[wrong].mean()) if wrong.any() else None,
            lowest=float(p.max(-1).min()),
        ),
        squares=[
            dict(
                square=r["square"],
                truth=letter(labels[i]),
                predicted=letter(found[i]),
                confidence=round(float(p[i].max()), 6),
            )
            for i, r in enumerate(info["squares"])
        ],
        scope="Diagnostic on one inspected image. Not an evaluation result.",
    )
    size = 512
    board = cv2.resize(image[y : y + h, x : x + w], (size, size))
    marked = frames(board, np.ones(64, bool), wrong)
    for i in np.flatnonzero(wrong):
        r, c = divmod(int(i), 8)
        text = f"{letter(labels[i])}>{letter(found[i])}"
        label(marked, text, c * 64 + 6, r * 64 + 60, 0.45, (30, 30, 200))
    row = dict(orientation=info["orientation"])
    tiles = [
        marked,
        drawn(found, row, size),
        confidence_board(p.max(-1), wrong, size),
    ]
    sheet = np.full((size + 40, 3 * size + 40, 3), 255, np.uint8)
    titles = ("Reference, errors marked", "Model C prediction", "Confidence (%)")
    for n, (tile, title) in enumerate(zip(tiles, titles, strict=True)):
        at = n * (size + 20)
        sheet[40:, at : at + size] = tile
        label(sheet, title, at + 4, 26, 0.6, (20, 20, 20))
    io.save_image(root / "previews" / "model_c_reference.png", sheet)
    io.write(root / "reports" / "model_c_reference.json", result)
    return result
