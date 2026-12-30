"""Progress against the checklist and missing combinations."""

from collections import Counter, defaultdict

from chessvision.dataset.classes import CLASSES
from chessvision.dataset.deduplication import fingerprint
from chessvision.evaluation.board_view import square_at

from .positions import plan
from .settings import CATEGORIES
from .squares import tone
from .store import Store

TONES = ("light", "dark")


def coordinates(orientation: str) -> list[str]:
    import chess

    return [chess.square_name(square_at(i, orientation)) for i in range(64)]


def class_coverage(rows: list[dict]) -> dict:
    """Counts of different sources, not only of squares."""
    sets = defaultdict(lambda: defaultdict(set))
    squares: Counter = Counter()
    for r in rows:
        for name, item in zip(coordinates(r["orientation"]), r["labels"], strict=True):
            squares[item, tone(name)] += 1
            found = sets[item]
            found[f"positions_{tone(name)}"].add(r["position_id"])
            found["positions"].add(r["position_id"])
            found["coordinates"].add(name)
            found["sizes"].add(tuple(r["board_size"]))
            found["sessions"].add(r["session"])
            if name in r["highlighted"]:
                found["highlighted"].add((r["position_id"], name))
    keys = ("positions", "coordinates", "sizes", "sessions", "highlighted")
    return {
        c.name: {f"squares_{t}": squares[c.name, t] for t in TONES}
        | {f"positions_{t}": len(sets[c.name][f"positions_{t}"]) for t in TONES}
        | {k: len(sets[c.name][k]) for k in keys}
        for c in CLASSES
    }


def missing(rows: list[dict], settings) -> list[str]:
    """Combinations below the configured minimum, most basic ones first."""
    table = class_coverage(rows)
    gaps = [
        f"{name} on {t} squares"
        for name, v in table.items()
        for t in TONES
        if v[f"positions_{t}"] < settings.minimum_positions
    ]
    for key, minimum in (
        ("sizes", settings.minimum_resolutions),
        ("sessions", settings.minimum_sessions),
    ):
        short = [n for n, v in table.items() if v[key] < minimum]
        if len(short) == len(CLASSES):
            gaps.append(f"all classes: fewer than {minimum} {key}")
        else:
            gaps += [f"{n}: fewer than {minimum} {key}" for n in short]
    if not table["empty"]["highlighted"]:
        gaps.append("empty highlighted squares")
    if not any(v["highlighted"] for k, v in table.items() if k != "empty"):
        gaps.append("pieces on highlighted squares")
    return gaps


def progress(store: Store) -> dict:
    """Everything the Studio panel and the stats command show."""
    training, final = store.boards("training"), store.boards("final")
    done = Counter(r["category"] for r in training)
    drawn = Counter(r["category"] for r in store.rendered())
    unique, seen = set(), 0
    for r in training:
        for pixels, name in zip(store.squares(r), r["labels"], strict=True):
            unique.add((name, fingerprint(pixels)))
            seen += 1
    counts = Counter(name for name, _ in unique)
    return dict(
        targets={
            c: dict(
                done=done[c] + drawn[c],
                real=done[c],
                drawn=drawn[c],
                target=store.settings.targets[c],
            )
            for c in CATEGORIES
        },
        final=dict(done=len(final), target=store.settings.final_target),
        boards=len(training),
        drawn=sum(drawn.values()),
        positions=len({r["position_id"] for r in training}),
        sizes=sorted({tuple(r["board_size"]) for r in training}),
        sessions=len({r["session"] for r in training}),
        squares=seen,
        unique_squares=len(unique),
        unique_per_class={c.name: counts[c.name] for c in CLASSES},
        rejected=sum(e["event"] == "reject" for e in store.events()),
        coverage=class_coverage(training),
        missing=missing(training, store.settings),
    )


def next_planned(store: Store, purpose: str, after: str | None = None) -> dict | None:
    """First planned position without an accepted board, cycling after one ID."""
    done = {(r["position_id"], r["orientation"]) for r in store.boards()}
    done |= {(r["position_id"], r["orientation"]) for r in store.rendered()}
    rows = [
        r
        for r in plan()
        if r["purpose"] == purpose and (r["position_id"], r["orientation"]) not in done
    ]
    if not rows:
        return None
    order = [r["id"] for r in plan()]
    if after in order:
        later = [r for r in rows if order.index(r["id"]) > order.index(after)]
        return (later or rows)[0]
    return rows[0]
