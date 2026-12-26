"""Fail closed on damaged data. Independently reconstruct source pixels and labels."""

import csv
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import manifest as io
from .board_renderer import recipe_for
from .classes import CLASSES, registry
from .dataset_builder import plan_at
from .dataset_splitter import quotas, split_for
from .deduplication import descriptor, fingerprint, leakage, near_pairs
from .labeler import labeled, sample_record
from .models import SPLITS
from .piece_assets import STYLES
from .position_generator import digest, replay

INVALID = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OSError,
    cv2.error,
    yaml.YAMLError,
    csv.Error,
)


def _check_csv(path: Path, samples: list[dict]) -> bool:
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream)) == [
            {k: str(v) for k, v in row.items()} for row in samples
        ]


def audit(root: Path) -> dict:
    """Mark ready only after all source, pixel, inventory and split checks pass."""
    reports = root / "reports"
    m = root / "manifests"
    if not m.is_dir():
        raise ValueError("Dataset manifest directory not found")
    io.write(
        reports / "quality_report.json", dict(training_ready=False, status="checking")
    )
    try:
        result = verify_into(root, reports)
    except INVALID as exc:
        result = dict(training_ready=False, errors=[f"Invalid dataset: {exc}"])
    io.write(reports / "quality_report.json", result)
    return result


def verify_into(root: Path, reports: Path) -> dict:
    """Recompute reports, optionally outside the source dataset."""
    m = root / "manifests"
    plan = plan_at(root)
    complete = io.read(root / "complete.json")
    stats = io.read(root / "reports" / "generation_statistics.json")
    samples = io.rows(m / "samples.jsonl")
    sources = io.rows(m / "sources.jsonl")
    errors = []
    if io.read(m / "classes.json") != registry():
        errors.append("Class registry mismatch")
    if not _check_csv(m / "samples.csv", samples):
        errors.append("CSV and JSONL disagree")
    if (
        complete["samples"] != len(samples)
        or complete["sources"] != len(sources)
        or complete["version"] != root.name
        or complete["attempts"] != stats["attempts"]
        or not len(sources) <= stats["attempts"] <= plan.limit
        or stats["accepted"] != len(samples)
        or stats["rejected"] != sum(stats["reasons"].values())
        or stats["generated"]
        != 64 * len(sources) + stats["reasons"].get("repeated_source", 0)
        or stats["generated"] != len(samples) + sum(stats["reasons"].values())
    ):
        errors.append("Inconsistent generation totals")
    files = {
        p.relative_to(root).as_posix()
        for split in SPLITS
        for p in (root / split).rglob("*")
        if p.is_file()
    }
    expected = {r["path"] for r in samples}
    missing = sorted(expected - files)
    orphan = sorted(files - expected)
    if missing or orphan:
        errors.append(f"Missing {len(missing)}, orphan {len(orphan)}")
    if (
        len(expected) != len(samples)
        or len({r["sample_id"] for r in samples}) != len(samples)
        or len({s["position_id"] for s in sources}) != len(sources)
        or len({s["board_id"] for s in sources}) != len(sources)
        or len({s["game_id"] for s in sources}) != len(sources)
    ):
        errors.append("Duplicate sample, board, game or placement")
    actual = Counter((r["split"], r["class_name"]) for r in samples)
    shortfall = {}
    for name, n in plan.targets.items():
        for split, count in quotas(n).items():
            if actual[split, name] != count:
                shortfall[f"{split}/{name}"] = count - actual[split, name]
    if stats["shortfall"] != shortfall:
        errors.append("Inconsistent generation shortfall")
    if shortfall:
        errors.append("Quota mismatch or missing classes")
    by_board = defaultdict(list)
    for row in samples:
        by_board[row["board_id"]].append(row)
    total = np.zeros(3)
    squares = np.zeros(3)
    train = 0
    signatures = []
    measured = []
    for source in sources:
        try:
            index = source["attempt"]
            split = split_for(index, plan.seed)
            spec = recipe_for(plan, index, split)
            if (
                source["split"] != split
                or source["recipe"] != asdict(spec)
                or source["seed"] != (plan.seed << 32) + index
                or source["board_id"] != digest(source["position_id"] + repr(spec))
            ):
                raise ValueError("Rendering or split metadata mismatch")
            board = replay(source)
            grid, images, labels = labeled(board, source)
        except INVALID as exc:
            errors.append(f"Source {source.get('board_id')}: {exc}")
            continue
        for row in by_board.pop(source["board_id"], []):
            try:
                i = row["index"]
                if type(i) is not int or not 0 <= i < 64:
                    raise ValueError("Invalid square index")
                rgb = cv2.cvtColor(
                    io.image(io.sample_path(root, row)), cv2.COLOR_BGR2RGB
                )
                value = fingerprint(rgb)
                measured.append(dict(row, fingerprint=value))
                signatures.append(
                    (labels[i].name, split, row["sample_id"], *descriptor(rgb))
                )
                expected_row = sample_record(source, i, labels[i], root.name, value)
                if (
                    row != expected_row
                    or grid.squares[i].algebraic != row["coordinate"]
                ):
                    raise ValueError(
                        "Invalid label, fingerprint, alignment or metadata"
                    )
                if not np.array_equal(rgb, images[i]):
                    raise ValueError("PNG differs from rendering")
                if labels[i].id and float(cv2.meanStdDev(rgb)[1].max()) < 4:
                    raise ValueError("Suspiciously blank foreground")
                if split == "train":
                    mean, std = cv2.meanStdDev(rgb)
                    total += mean.ravel()
                    squares += (mean**2 + std**2).ravel()
                    train += 1
            except INVALID as exc:
                errors.append(f"{row.get('sample_id')}: {exc}")
    if by_board:
        errors.append("Unverified or missing sources")
    report = leakage(measured)
    report.update(near_pairs(signatures))
    report["verified_files"] = len(measured)
    report["protocol"] = plan.protocol
    if plan.protocol == "style" and any(
        (r["style"] == STYLES[-1]) != (r["split"] == "test") for r in samples
    ):
        errors.append("Held-out style crossed split")
    if not report["isolated"] or report["exact_duplicates"]:
        errors.append("Exact duplicate or source leakage")
    io.write(reports / "leakage_report.json", report)
    mean = total / max(1, train)
    std = np.sqrt(np.maximum(0, squares / max(1, train) - mean**2))
    dist = [
        dict(
            class_id=c.id,
            name=c.name,
            **{s: actual[s, c.name] for s in SPLITS},
            total=sum(actual[s, c.name] for s in SPLITS),
            themes=len({r["theme"] for r in samples if r["class_id"] == c.id}),
            styles=len({r["style"] for r in samples if r["class_id"] == c.id}),
        )
        for c in CLASSES
    ]
    io.write_csv(reports / "class_distribution.csv", dist)
    counts = {
        key: dict(Counter(r[key] for r in samples))
        for key in (
            "class_name",
            "split",
            "theme",
            "style",
            "orientation",
            "resolution",
        )
    }
    summary = dict(
        version=root.name,
        counts=counts,
        unique_games=len({s["game_id"] for s in sources}),
        unique_positions=len({s["position_id"] for s in sources}),
        contributing_games=len({r["game_id"] for r in samples}),
        contributing_positions=len({r["position_id"] for r in samples}),
        categories=dict(Counter(s["category"] for s in sources)),
        training_samples=train,
        training_rgb_mean=(mean / 255).tolist(),
        training_rgb_std=(std / 255).tolist(),
        **stats,
    )
    io.write(reports / "summary.json", summary)
    flags = root / "reports" / "flags.json"
    if flags.exists() and io.read(flags):
        errors.append("Pending manual review")
    return dict(
        training_ready=not errors,
        errors=errors,
        missing=missing,
        orphans=orphan,
        shortfall=shortfall,
        accepted=len(samples),
        verified_images=len(measured),
        exact_duplicates=report["exact_duplicates"],
        isolated=report["isolated"],
        near_candidates=report["near_candidates"],
        near_cross_split=report["near_cross_split"],
        classes=dist,
    )
