"""Versioned 64x64 dataset. Source positions are split before anything else."""

from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from chessvision import __version__
from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES, category, registry
from chessvision.dataset.deduplication import descriptor, fingerprint, near_pairs

from . import squares as px
from .coverage import class_coverage, coordinates, missing
from .store import START_ID, Store

SPLITS = ("train", "validation", "test")


def groups(rows: list[dict]) -> list[list[dict]]:
    """Boards that share a position or a game always stay together."""
    owner: dict[tuple, int] = {}
    parts: dict[int, list[dict]] = {}
    for n, row in enumerate(rows):
        keys = [("position", row["position_id"]), ("game", row["game_id"])]
        joined = {owner[k] for k in keys if k in owner}
        merged = [row]
        for old in joined:
            merged += parts.pop(old)
        parts[n] = merged
        for r in merged:
            owner["position", r["position_id"]] = n
            owner["game", r["game_id"]] = n
    return [sorted(v, key=lambda r: r["id"]) for v in parts.values()]


def assign(rows: list[dict], share: float, seed: int, pinned=()) -> dict[str, str]:
    """Board ID to split. Boards whose pieces were cut out stay in training.
    Final sessions are the test part by definition.

       The order depends only on the seed and the positions, so the result is the
       same on every computer. Every category keeps at least one training group.
    """
    split = {r["id"]: "test" for r in rows if r["purpose"] == "final"}
    training = [r for r in rows if r["purpose"] == "training"]
    found = groups(training)

    def key(group):
        name = min(r["position_id"] for r in group)
        return sha256(f"{seed}:{name}".encode()).hexdigest()

    found.sort(key=key)
    wanted = round(share * len(found)) if len(found) >= 3 else 0
    left = Counter(g[0]["category"] for g in found)
    taken: Counter = Counter()
    # The category with the smallest validation share so far goes next.
    while sum(taken.values()) < wanted:
        options = [
            g
            for g in found
            if g[0]["id"] not in split
            and left[g[0]["category"]] > 1
            and all(
                r["position_id"] != START_ID
                and f"{r['id']}_r{r['revision']}" not in pinned
                for r in g
            )
        ]
        if not options:
            break
        total = Counter(g[0]["category"] for g in found)
        best = min(
            options,
            key=lambda g: (
                taken[g[0]["category"]] / total[g[0]["category"]],
                found.index(g),
            ),
        )
        for r in best:
            split[r["id"]] = "validation"
        taken[best[0]["category"]] += 1
        left[best[0]["category"]] -= 1
    for r in training:
        split.setdefault(r["id"], "train")
    return split


def split_boards(store: Store) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Real boards, usable drawn boards and the split of both.

    Drawn boards enter training only. A drawing that shares its position or game
    with a validation or test board is left out.
    """
    rows, drawn = store.boards(), store.rendered()
    settings = store.settings
    pinned = {name for r in drawn for name in r["sources"]}
    split = assign(rows, settings.validation_share, settings.split_seed, pinned)
    closed = {
        r[key]
        for r in rows
        if split[r["id"]] != "train"
        for key in ("position_id", "game_id")
    }
    drawn = [r for r in drawn if not {r["position_id"], r["game_id"]} & closed]
    return rows, drawn, split | {r["id"]: "train" for r in drawn}


def collect(store: Store, rows: list[dict], split: dict[str, str]):
    """Training keeps every different square once, with its number of uses."""
    samples, pixels, first = [], [], {}
    for r in rows:
        part = split[r["id"]]
        for name, item, image in zip(
            coordinates(r["orientation"]), r["labels"], store.squares(r), strict=True
        ):
            key = fingerprint(image)
            if part == "train" and key in first:
                old = samples[first[key]]
                if old["class_name"] != item:
                    raise ValueError(
                        f"Same pixels, two labels: {old['sample_id']} "
                        f"{old['class_name']} and {r['id']} {name} {item}"
                    )
                old["occurrences"] += 1
                continue
            if part == "train":
                first[key] = len(samples)
            sid = f"{r['id']}_r{r['revision']}_{name}"
            samples.append(
                dict(
                    sample_id=sid,
                    path=f"{part}/{item}/{sid}.png",
                    split=part,
                    class_id=category(item).id,
                    class_name=item,
                    square=name,
                    tone=px.tone(name),
                    highlighted=name in r["highlighted"],
                    board_id=r["id"],
                    position_id=r["position_id"],
                    game_id=r["game_id"],
                    session=r["session"],
                    rendered=r["status"] == "rendered",
                    category=r["category"],
                    source_square=[v // 8 for v in r["board_size"]],
                    fingerprint=key,
                    occurrences=1,
                )
            )
            pixels.append(image)
    return samples, pixels


def isolation(rows: list[dict], split: dict[str, str]) -> dict:
    result = {}
    for key in ("position_id", "game_id", "board_fingerprint", "raw_sha256"):
        owners = defaultdict(set)
        for r in rows:
            owners[r[key]].add(split[r["id"]])
        result[key] = sum(len(v) > 1 for v in owners.values())
    return result


def normalization(images: list[np.ndarray]) -> dict:
    """RGB mean and standard deviation over all different training squares."""
    if not images:
        return dict(mean=None, std=None, squares=0)
    x = np.stack(images).astype(np.float64) / 255
    return dict(
        mean=x.mean((0, 1, 2)).tolist(),
        std=x.std((0, 1, 2)).tolist(),
        squares=len(images),
        source="unique training squares, before augmentation",
    )


def highlight_colors(store: Store, rows: list[dict]) -> dict[str, list]:
    """Measured RGB of marked training squares. Never a guessed tint."""
    found = defaultdict(set)
    for r in rows:
        w, h = r["board_size"]
        for s in px.cut(store.crop(r), (0, 0, w, h), r["orientation"]):
            if s.algebraic in r["highlighted"]:
                value = tuple(int(v) for v in px.background(s.image)[::-1].round())
                found[px.tone(s.algebraic)].add(value)
    return {k: sorted(map(list, v)) for k, v in sorted(found.items())}


def readiness(store: Store, rows, drawn, split) -> list[str]:
    """Reasons why training should wait. An empty list means ready."""
    training = [r for r in rows if r["purpose"] == "training"]
    parts = {k: [r for r in rows if split[r["id"]] == k] for k in SPLITS}
    done = Counter(r["category"] for r in [*training, *drawn])
    reasons = [
        f"{k}: {done[k]} of {v} boards"
        for k, v in store.settings.targets.items()
        if done[k] < v
    ]
    if len(parts["test"]) < store.settings.final_target:
        reasons.append(
            f"final: {len(parts['test'])} of {store.settings.final_target} boards"
        )
    if not parts["validation"]:
        reasons.append("no validation position")
    reasons += [f"collection: {g}" for g in missing(training, store.settings)]
    table = class_coverage(parts["train"] + drawn)
    reasons += [
        f"train split: no {c.name} on {t} squares"
        for c in CLASSES
        for t in ("light", "dark")
        if not table[c.name][f"positions_{t}"]
    ]
    return reasons


def export(store: Store, output: Path | None = None) -> dict:
    """Write one immutable dataset version from the accepted boards."""
    state = store.validate()
    if not state["valid"]:
        found = state["problems"] + state["label_conflicts"]
        raise ValueError(f"Collection is not valid: {found[:3]}")
    rows, drawn, split = split_boards(store)
    if not any(r["purpose"] == "training" for r in rows):
        raise ValueError("No accepted training board")
    settings = store.settings
    everything = [*rows, *drawn]
    leaks = isolation(everything, split)
    if any(leaks.values()):
        raise ValueError(f"Sources cross the splits: {leaks}")
    samples, pixels = collect(store, everything, split)
    by_split = {
        k: [i for i, s in enumerate(samples) if s["split"] == k] for k in SPLITS
    }
    train = {samples[i]["fingerprint"] for i in by_split["train"]}
    shared = {
        k: sum(samples[i]["fingerprint"] in train for i in by_split[k])
        for k in ("validation", "test")
    }
    signature = sha256(
        "\n".join(
            f"{s['path']}|{s['fingerprint']}|{s['occurrences']}" for s in samples
        ).encode()
    ).hexdigest()
    target = (output or store.root / "exports") / f"specialist_v1_{signature[:12]}"
    if (target / "complete.json").is_file():
        verify(target)
        return io.read(target / "complete.json") | dict(folder=str(target))
    for s, image in zip(samples, pixels, strict=True):
        io.save_image(target / s["path"], image[:, :, ::-1])
    items = [
        (s["class_name"], s["split"], s["sample_id"], *descriptor(image))
        for s, image in zip(samples, pixels, strict=True)
    ]
    near = near_pairs(items)
    pairs = near.pop("review_pairs")
    training = [r for r in rows if split[r["id"]] == "train"]
    pictures = []
    for r in training:
        for name, item, image in zip(
            coordinates(r["orientation"]), r["labels"], store.squares(r), strict=True
        ):
            if name not in r["highlighted"]:
                pictures.append((item, px.tone(name), image))
    alphas = px.mattes(pictures)
    folder = target / "manifests"
    for name, rgba in alphas.items():
        # RGBA in memory, stored by OpenCV as BGRA.
        io.save_image(folder / "mattes" / f"{name}.png", rgba[:, :, [2, 1, 0, 3]])
    for k in SPLITS:
        io.write_rows(folder / f"{k}.jsonl", [samples[i] for i in by_split[k]])
    io.write_rows(
        folder / "boards.jsonl", [dict(r, split=split[r["id"]]) for r in everything]
    )
    io.write(folder / "classes.json", registry())
    stats = normalization([pixels[i] for i in by_split["train"]])
    io.write(folder / "normalization.json", stats)
    colors = highlight_colors(store, training)
    io.write(folder / "highlights.json", colors)
    io.write(target / "reports" / "near_duplicates.json", pairs)
    usual = defaultdict(list)
    for item, shade, image in pictures:
        if item == "empty":
            usual[shade].append(px.background(image))
    io.write(
        folder / "square_colors.json",
        {k: np.median(v, 0).round().astype(int).tolist() for k, v in usual.items()},
    )
    reasons = readiness(store, rows, drawn, split)
    result = dict(
        version=target.name,
        signature=signature,
        created_at=datetime.now().isoformat(timespec="seconds"),
        chessvision=__version__,
        theme_id=settings.theme_id,
        style_id=settings.style_id,
        boards=dict(Counter(split[r["id"]] for r in rows)),
        positions={
            k: len({r["position_id"] for r in rows if split[r["id"]] == k})
            for k in SPLITS
        },
        squares={k: len(v) for k, v in by_split.items()},
        drawn_boards=len(drawn),
        drawn_squares=sum(s["rendered"] for s in samples),
        train_occurrences=sum(samples[i]["occurrences"] for i in by_split["train"]),
        per_class={
            c.name: {
                k: sum(samples[i]["class_name"] == c.name for i in v)
                for k, v in by_split.items()
            }
            for c in CLASSES
        },
        source_isolation=leaks,
        # Expected in one fixed style, so it is reported and not hidden.
        squares_also_in_train=shared,
        near_duplicates=near,
        normalization=stats,
        mattes=sorted(alphas),
        highlight_colors=colors,
        training_ready=not reasons,
        open_points=reasons,
    )
    io.write(target / "complete.json", result)
    return result | dict(folder=str(target))


def verify(folder: Path) -> dict:
    """Read every exported file again before it is used."""
    if not (folder / "complete.json").is_file():
        raise ValueError(f"Incomplete export: {folder.name}")
    info = io.read(folder / "complete.json")
    rows = [r for k in SPLITS for r in io.rows(folder / f"manifests/{k}.jsonl")]
    order = {
        r["id"]: n for n, r in enumerate(io.rows(folder / "manifests/boards.jsonl"))
    }
    rows.sort(key=lambda s: order[s["board_id"]])
    for s in rows:
        if (
            fingerprint(io.image(io.sample_path(folder, s))[:, :, ::-1])
            != (s["fingerprint"])
        ):
            raise ValueError(f"Exported square changed: {s['sample_id']}")
    text = "\n".join(f"{s['path']}|{s['fingerprint']}|{s['occurrences']}" for s in rows)
    if sha256(text.encode()).hexdigest() != info["signature"]:
        raise ValueError("Export signature differs")
    return info
