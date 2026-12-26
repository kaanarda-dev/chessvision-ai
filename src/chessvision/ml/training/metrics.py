"""Classification metrics from one confusion matrix, without PyTorch."""

import numpy as np

from chessvision.dataset.classes import CLASSES

N = len(CLASSES)
GROUPS = dict(empty=(0,), white=tuple(range(1, 7)), black=tuple(range(7, 13)))


def confusion_matrix(labels, predictions) -> np.ndarray:
    """Rows are true classes, columns are predictions."""
    labels, predictions = (np.asarray(a, np.int64) for a in (labels, predictions))
    if labels.shape != predictions.shape or labels.ndim != 1:
        raise ValueError("Expected two label vectors of equal length")
    for a in (labels, predictions):
        if a.size and not (0 <= a.min() and a.max() < N):
            raise ValueError("Class ID outside the registry")
    return np.bincount(labels * N + predictions, minlength=N * N).reshape(N, N)


def _ratio(a, b):
    """Undefined ratios count as zero, which never flatters a model."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def summarize(matrix: np.ndarray) -> dict:
    hits = np.diag(matrix)
    support, predicted = matrix.sum(1), matrix.sum(0)
    precision, recall = _ratio(hits, predicted), _ratio(hits, support)
    f1 = _ratio(2 * hits, support + predicted)
    total = int(matrix.sum())
    # Classes without samples would add meaningless zeros to macro averages.
    present = support > 0
    macro = {
        name: float(values[present].mean()) if present.any() else 0.0
        for name, values in (("precision", precision), ("recall", recall), ("f1", f1))
    }
    groups = {}
    for name, ids in GROUPS.items():
        ids = np.array(ids)
        count = int(support[ids].sum())
        inside = present[ids]
        groups[name] = dict(
            support=count,
            errors=count - int(hits[ids].sum()),
            recall=float(hits[ids].sum() / count) if count else 0.0,
            macro_f1=float(f1[ids][inside].mean()) if inside.any() else 0.0,
        )
    return dict(
        samples=total,
        accuracy=float(hits.sum() / total) if total else 0.0,
        macro_precision=macro["precision"],
        macro_recall=macro["recall"],
        macro_f1=macro["f1"],
        weighted_f1=float((f1 * support).sum() / total) if total else 0.0,
        groups=groups,
        classes=[
            dict(
                class_id=c.id,
                class_name=c.name,
                precision=float(precision[c.id]),
                recall=float(recall[c.id]),
                f1=float(f1[c.id]),
                support=int(support[c.id]),
                missed=int(support[c.id] - hits[c.id]),
                false_positives=int(predicted[c.id] - hits[c.id]),
            )
            for c in CLASSES
        ],
    )


def selection_key(row: dict) -> tuple:
    """Macro F1, then lower loss, higher accuracy and earlier epoch."""
    return (
        row["val_macro_f1"],
        -row["val_loss"],
        row["val_accuracy"],
        -row["epoch"],
    )


def early_stop_epoch(history: list[dict], patience: int = 7) -> int | None:
    """Report where patience would have ended training. Nothing is stopped."""
    best, last = None, 0
    for row in history:
        key = selection_key(row)[:2]
        if best is None or key > best:
            best, last = key, row["epoch"]
        elif row["epoch"] - last >= patience:
            return row["epoch"]
    return None
