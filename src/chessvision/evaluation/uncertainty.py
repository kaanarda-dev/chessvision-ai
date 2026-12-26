"""Paired cluster bootstrap. The cluster is one source position from one game."""

from math import comb

import numpy as np

from .metrics import BINS

REPLICATES = 10_000
MEASURES = ("accuracy", "occupied_accuracy", "macro_f1", "exact_accuracy", "ece")


def _sums(labels, probabilities) -> dict[str, np.ndarray]:
    """Per-position totals. Any resample is a weighted sum of these rows."""
    n = len(labels)
    top = probabilities.max(-1)
    predicted = probabilities.argmax(-1)
    correct = predicted == labels
    confusion = np.zeros((n, 169))
    calibration = np.zeros((n, BINS))
    edges = np.linspace(0, 1, BINS + 1)
    bins = np.clip(np.digitize(top, edges, right=True) - 1, 0, BINS - 1)
    for i in range(n):
        confusion[i] = np.bincount(labels[i] * 13 + predicted[i], minlength=169)
        calibration[i] = np.bincount(
            bins[i], weights=correct[i] - top[i], minlength=BINS
        )
    return dict(
        confusion=confusion, calibration=calibration, exact=correct.all(1) * 1.0
    )


def _measure(sums: dict, weights: np.ndarray) -> dict[str, np.ndarray]:
    matrix = (weights @ sums["confusion"]).reshape(-1, 13, 13)
    hits = np.diagonal(matrix, axis1=1, axis2=2)
    support, predicted = matrix.sum(2), matrix.sum(1)
    total = support.sum(1)
    f1 = 2 * hits / np.maximum(support + predicted, 1)
    present = support > 0
    return dict(
        accuracy=hits.sum(1) / total,
        occupied_accuracy=hits[:, 1:].sum(1) / support[:, 1:].sum(1),
        macro_f1=(f1 * present).sum(1) / present.sum(1),
        exact_accuracy=weights @ sums["exact"] / weights.sum(1),
        ece=np.abs(weights @ sums["calibration"]).sum(1) / total,
    )


def interval(values) -> list[float]:
    return [float(v) for v in np.percentile(values, (2.5, 97.5))]


def bootstrap(results: dict, seed: int, replicates=REPLICATES) -> dict:
    """results[model][domain] = (labels, probabilities) with matched positions.

    One set of weights serves every model and domain. Differences therefore
    keep the pairing.
    """
    first = next(iter(next(iter(results.values())).values()))[0]
    n = len(first)
    if any(len(d[0]) != n for m in results.values() for d in m.values()):
        raise ValueError("Paired resampling needs identical positions")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=replicates).astype(np.float64)
    ones = np.ones((1, n))
    point, draws = {}, {}
    for model, domains in results.items():
        for domain, (labels, p) in domains.items():
            sums = _sums(labels, p)
            point[model, domain] = {
                k: float(v[0]) for k, v in _measure(sums, ones).items()
            }
            draws[model, domain] = _measure(sums, weights)

    def entry(name, terms):
        """Signed sum of cells, for one measure."""
        value = sum(s * point[c][name] for s, c in terms)
        return dict(
            value=value, interval=interval(sum(s * draws[c][name] for s, c in terms))
        )

    def table(terms):
        return {name: entry(name, terms) for name in MEASURES}

    models = list(results)
    out = dict(
        clusters=n,
        replicates=replicates,
        seed=seed,
        cells={f"{m}/{d}": table([(1, (m, d))]) for m, d in point},
        domain_effects={},
        model_differences={},
    )
    for m in models:
        cells = {d: (m, d) for d in results[m]}
        for d in ("D2", "D3", "D4"):
            out["domain_effects"][f"{m}/{d}-D1"] = table(
                [(1, cells[d]), (-1, cells["D1"])]
            )
        out["domain_effects"][f"{m}/interaction"] = table(
            [(1, cells["D4"]), (-1, cells["D2"]), (-1, cells["D3"]), (1, cells["D1"])]
        )
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            for d in results[a]:
                out["model_differences"][f"{b}-{a}/{d}"] = table(
                    [(1, (b, d)), (-1, (a, d))]
                )
    return out


def sign_test(first, second) -> dict:
    """Exact two-sided test on boards that only one of two models solved."""
    first, second = np.asarray(first, bool), np.asarray(second, bool)
    a, b = int((first & ~second).sum()), int((second & ~first).sum())
    n = a + b
    tail = sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n
    return dict(only_first=a, only_second=b, p_value=min(1.0, 2 * tail))


# Two-sided 95 percent Student t quantiles for 1 to 9 degrees of freedom.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262)


def small_sample(values) -> dict:
    """Mean and t interval of a few independent units, such as piece styles."""
    v = np.asarray(values, np.float64)
    if not 2 <= len(v) <= 10:
        raise ValueError("Expected two to ten units")
    half = T95[len(v) - 2] * v.std(ddof=1) / np.sqrt(len(v))
    return dict(
        units=len(v),
        mean=float(v.mean()),
        low=float(v.mean() - half),
        high=float(v.mean() + half),
        minimum=float(v.min()),
        maximum=float(v.max()),
    )
