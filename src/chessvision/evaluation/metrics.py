"""Square, board and confidence metrics without PyTorch.

Every function takes labels (boards, 64) and probabilities (boards, 64, 13).
"""

import numpy as np

from chessvision.ml.training.metrics import confusion_matrix, summarize

THRESHOLDS = (0.80, 0.90, 0.95, 0.99)
BINS = 15


def piece_type(ids):
    """0 empty, 1 to 6 pawn to king."""
    ids = np.asarray(ids)
    return np.where(ids == 0, 0, (ids - 1) % 6 + 1)


def color(ids):
    """0 empty, 1 white, 2 black."""
    ids = np.asarray(ids)
    return np.where(ids == 0, 0, (ids - 1) // 6 + 1)


def _share(values) -> float | None:
    """None marks an undefined average. It is never replaced by zero."""
    values = np.asarray(values)
    return float(values.mean()) if values.size else None


def check(labels, probabilities):
    labels = np.asarray(labels)
    p = np.asarray(probabilities, np.float64)
    if labels.ndim != 2 or labels.shape[1] != 64 or p.shape != (*labels.shape, 13):
        raise ValueError("Expected complete boards with 64 squares and 13 classes")
    if not np.isfinite(p).all() or np.abs(p.sum(-1) - 1).max() > 1e-6:
        raise ValueError("Expected finite probabilities that sum to one")
    return labels, p


def square_metrics(labels, predicted) -> dict:
    y, z = np.asarray(labels).ravel(), np.asarray(predicted).ravel()
    matrix = confusion_matrix(y, z)
    result = summarize(matrix)
    occupied = y > 0
    present = [c for c in result["classes"][1:] if c["support"]]
    result.update(
        empty_accuracy=_share((z == y)[~occupied]),
        occupied_accuracy=_share((z == y)[occupied]),
        occupied_macro_f1=_share([c["f1"] for c in present]),
        white_accuracy=_share((z == y)[color(y) == 1]),
        black_accuracy=_share((z == y)[color(y) == 2]),
        # A piece that is called empty counts as wrong in both.
        piece_type_accuracy=_share((piece_type(z) == piece_type(y))[occupied]),
        piece_color_accuracy=_share((color(z) == color(y))[occupied]),
        occupancy_accuracy=_share((z > 0) == occupied),
        errors=int((z != y).sum()),
        occupied_errors=int((z != y)[occupied].sum()),
        occupied=int(occupied.sum()),
        confusion=matrix.tolist(),
        confusion_normalized=(matrix / np.maximum(matrix.sum(1, keepdims=True), 1))
        .round(6)
        .tolist(),
    )
    return result


def board_metrics(labels, predicted) -> dict:
    """Measured on complete boards. Never derived from square accuracy."""
    labels, predicted = np.asarray(labels), np.asarray(predicted)
    wrong = labels != predicted
    errors = wrong.sum(1)
    pieces = (wrong & (labels > 0)).sum(1)
    return dict(
        boards=len(errors),
        exact=int((errors == 0).sum()),
        exact_accuracy=_share(errors == 0),
        one_error=_share(errors == 1),
        two_errors=_share(errors == 2),
        three_or_more=_share(errors >= 3),
        all_occupied_correct=_share(pieces == 0),
        mean_errors=float(errors.mean()),
        median_errors=float(np.median(errors)),
        max_errors=int(errors.max()),
        histogram=np.bincount(errors, minlength=65).tolist(),
    )


def reliability(confidence, correct, bins=BINS) -> list[dict]:
    """Equal-width bins, right edge included."""
    confidence = np.asarray(confidence).ravel()
    correct = np.asarray(correct).ravel()
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(confidence, edges, right=True) - 1, 0, bins - 1)
    return [
        dict(
            low=float(edges[b]),
            high=float(edges[b + 1]),
            count=int((index == b).sum()),
            confidence=_share(confidence[index == b]),
            accuracy=_share(correct[index == b]),
        )
        for b in range(bins)
    ]


def ece(table: list[dict]) -> float:
    total = sum(r["count"] for r in table)
    return sum(
        r["count"] * abs(r["accuracy"] - r["confidence"]) for r in table if r["count"]
    ) / max(total, 1)


def confidence_metrics(labels, probabilities) -> dict:
    y = np.asarray(labels).ravel()
    p = np.asarray(probabilities, np.float64).reshape(-1, 13)
    ordered = np.sort(p, 1)
    top, margin = ordered[:, -1], ordered[:, -1] - ordered[:, -2]
    correct = p.argmax(1) == y
    entropy = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(1)
    onehot = np.eye(13)[y]
    table = reliability(top, correct)
    pieces = y > 0
    piece_table = reliability(top[pieces], correct[pieces])
    high = []
    for t in THRESHOLDS:
        kept = top >= t
        high.append(
            dict(
                threshold=t,
                squares=int(kept.sum()),
                errors=int((kept & ~correct).sum()),
                share_of_errors=_share(kept[~correct]),
                error_rate=_share(~correct[kept]),
                occupied_errors=int((kept & ~correct & pieces).sum()),
            )
        )
    return dict(
        mean_confidence=_share(top),
        mean_confidence_correct=_share(top[correct]),
        mean_confidence_incorrect=_share(top[~correct]),
        mean_margin=_share(margin),
        mean_margin_incorrect=_share(margin[~correct]),
        mean_entropy=_share(entropy),
        mean_entropy_correct=_share(entropy[correct]),
        mean_entropy_incorrect=_share(entropy[~correct]),
        ece=ece(table),
        occupied_ece=ece(piece_table),
        occupied_mean_confidence=_share(top[pieces]),
        brier=float(((p - onehot) ** 2).sum(1).mean()),
        occupied_brier=_share(((p - onehot) ** 2).sum(1)[pieces]),
        high_confidence=high,
        reliability=table,
        occupied_reliability=piece_table,
    )


def evaluate(labels, probabilities, losses) -> dict:
    """All metrics of one model on one domain."""
    labels, p = check(labels, probabilities)
    predicted = p.argmax(-1)
    losses = np.asarray(losses, np.float64)
    return dict(
        loss=float(losses.mean()),
        occupied_loss=_share(losses[labels > 0]),
        squares=square_metrics(labels, predicted),
        boards=board_metrics(labels, predicted),
        confidence=confidence_metrics(labels, p),
    )
