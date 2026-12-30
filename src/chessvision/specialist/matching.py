"""Template matching with three similarity measures. Pixels only, no FEN."""

from hashlib import sha256

import numpy as np

from chessvision.ml.training.metrics import confusion_matrix, summarize

from . import squares as px
from .baseline import EDGE, TemplateMatcher

METHODS = ("mse", "ncc", "silhouette")
FLAT = 0.01  # Standard deviation of a square without any structure, 0 to 1.
SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
LUMA = np.array((0.299, 0.587, 0.114))


def template_fingerprint(squares: np.ndarray, labels) -> str:
    digest = sha256(np.asarray(labels, np.int64).tobytes())
    digest.update(np.ascontiguousarray(squares).tobytes())
    return digest.hexdigest()


def _shifted(squares, dy, dx):
    return squares[:, EDGE + dy : 64 - EDGE + dy, EDGE + dx : 64 - EDGE + dx]


def _standard(squares) -> tuple[np.ndarray, np.ndarray]:
    """Zero mean and unit length per square. Flat squares are only marked."""
    x = squares.reshape(len(squares), -1).astype(np.float32) / 255
    x -= x.mean(1, keepdims=True)
    flat = x.std(1) < FLAT
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(flat[:, None], 0, x / np.maximum(length, 1e-6)), flat


class Matcher:
    """Nearest reference. costs() is lower for a better match."""

    def __init__(self, squares: np.ndarray, labels, method: str = "mse"):
        if method not in METHODS:
            raise ValueError(f"Method must be one of {', '.join(METHODS)}")
        self.method, self.base = method, TemplateMatcher(squares, labels)
        if len(self.base.labels) != len(labels):
            raise ValueError("Templates must be different squares")
        self.labels = self.base.labels
        self.fingerprint = template_fingerprint(squares, labels)
        if method == "ncc":
            self.unit, self.flat = _standard(_shifted(squares, 0, 0))
        elif method == "silhouette":
            self.shape, self.light = self._outline(squares)
            self.shape = _shifted(self.shape, 0, 0).reshape(len(squares), -1)

    @staticmethod
    def _outline(squares):
        """Mask and mean brightness of the piece. An empty square has no mask."""
        masks = np.stack([px.silhouette(s) for s in squares]).astype(np.float32)
        masks[masks.mean((1, 2)) < px.OCCUPIED] = 0
        light = np.array(
            [
                float((s[m > 0] @ LUMA).mean()) / 255 if m.any() else 0.0
                for s, m in zip(squares, masks, strict=True)
            ]
        )
        return masks, light

    def costs(self, squares: np.ndarray) -> np.ndarray:
        if self.method == "mse":
            return self.base.distances(squares)
        best = np.full((len(squares), len(self.labels)), np.inf)
        if self.method == "ncc":
            for shift in SHIFTS:
                unit, flat = _standard(_shifted(squares, *shift))
                # Correlation is undefined without variance. Two flat squares
                # match, a flat and a structured one do not.
                r = np.where(flat[:, None] & self.flat, 1.0, unit @ self.unit.T)
                best = np.minimum(best, 1 - r)
            return best
        masks, light = self._outline(squares)
        for shift in SHIFTS:
            part = _shifted(masks, *shift).reshape(len(masks), -1)
            both = part @ self.shape.T
            union = part.sum(1)[:, None] + self.shape.sum(1) - both
            overlap = np.where(union > 0, both / np.maximum(union, 1), 1.0)
            best = np.minimum(best, 1 - overlap)
        return best + np.abs(light[:, None] - self.light)

    def decide(self, squares: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Class, cost and distance to the best other class. No probabilities."""
        costs = self.costs(squares)
        index = costs.argmin(1)
        found, best = self.labels[index], costs.min(1)
        other = np.where(self.labels == found[:, None], np.inf, costs).min(1)
        return found, best, other - best

    def predict(self, squares: np.ndarray) -> np.ndarray:
        return self.decide(squares)[0]

    def leave_one_out(self, squares: np.ndarray) -> np.ndarray:
        """Classify every template with all other templates."""
        costs = self.costs(squares)
        np.fill_diagonal(costs, np.inf)
        return self.labels[costs.argmin(1)]


def select_method(train, train_labels, validation, validation_labels) -> dict:
    """Validation macro F1, then leave-one-out accuracy, then the fixed order."""
    table = []
    for method in METHODS:
        matcher = Matcher(train, train_labels, method)
        scores = summarize(
            confusion_matrix(validation_labels, matcher.predict(validation))
        )
        inner = matcher.leave_one_out(train) == train_labels
        table.append(
            dict(
                method=method,
                validation_macro_f1=scores["macro_f1"],
                validation_accuracy=scores["accuracy"],
                leave_one_out_accuracy=float(inner.mean()),
                leave_one_out_errors=int((~inner).sum()),
            )
        )
    best = max(
        table,
        key=lambda r: (
            r["validation_macro_f1"],
            r["leave_one_out_accuracy"],
            -METHODS.index(r["method"]),
        ),
    )
    return dict(
        method=best["method"],
        templates=len(train),
        templates_per_class=np.bincount(train_labels, minlength=13).tolist(),
        fingerprint=template_fingerprint(train, train_labels),
        candidates=table,
    )
