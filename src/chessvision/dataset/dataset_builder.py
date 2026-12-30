"""Board-transaction generation. Resume replays only the unfinished transaction."""

import json
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from random import Random
from time import perf_counter
from uuid import uuid4

import chess
import cv2
import numpy as np
import psutil
import yaml

from chessvision import __version__

from . import manifest as io
from .board_renderer import recipe_for
from .classes import registry
from .dataset_splitter import quotas, split_for
from .deduplication import fingerprint
from .labeler import labeled, sample_record
from .models import Plan
from .piece_assets import ASSETS
from .position_generator import checked, digest, generate
from .themes import THEMES

COMPATIBLE = {
    (new, old)
    for new, olds in {
        "0.5.0": ("0.4.0",),
        "0.6.0": ("0.4.0", "0.5.0"),
        "0.7.0": ("0.4.0", "0.5.0", "0.6.0"),
        "0.8.0": ("0.4.0", "0.5.0", "0.6.0", "0.7.0"),
        "0.9.0": ("0.4.0", "0.5.0", "0.6.0", "0.7.0", "0.8.0"),
        "0.10.0": ("0.4.0", "0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0"),
        "0.11.0": (
            "0.4.0",
            "0.5.0",
            "0.6.0",
            "0.7.0",
            "0.8.0",
            "0.9.0",
            "0.10.0",
        ),  # fmt: skip
        "0.11.1": (
            "0.4.0",
            "0.5.0",
            "0.6.0",
            "0.7.0",
            "0.8.0",
            "0.9.0",
            "0.10.0",
            "0.11.0",
        ),  # fmt: skip
    }.items()
    for old in olds
}


def config_for(plan: Plan, version: str) -> dict:
    return dict(
        version=version,
        application=__version__,
        plan=plan.serialize(),
        chess=chess.__version__,
        opencv=cv2.__version__,
        numpy=np.__version__,
        renderer="procedural-v1",
        assets=ASSETS,
    )


def estimate(plan: Plan) -> int:
    """Conservative uncompressed PNG + metadata, staging, preview allowance."""
    return sum(plan.targets.values()) * 23000 + 20 * 1024**2


def plan_at(root: Path) -> Plan:
    doc = yaml.safe_load(
        (root / "manifests" / "dataset_config.yaml").read_text(encoding="utf8")
    )
    plan = Plan(**doc["plan"])
    expected = config_for(plan, root.name)
    # Phases 5 to 7 retain the procedural-v1 renderer and class contract unchanged.
    # Extend this list only after confirming that a release does the same.
    if (__version__, doc["application"]) in COMPATIBLE:
        expected["application"] = doc["application"]
    if doc != expected:
        raise ValueError("Dataset version, recipe or library versions do not match")
    return plan


def _design(row: dict) -> tuple | None:
    """Do not count antialiasing/resolution changes alone on a flat board."""
    if THEMES[row["theme"]][2] != "flat":
        return None
    r, c = divmod(row["index"], 8)
    label = row["coordinate"] if row["labels"] and (r == 7 or c == 0) else ""
    shape = (
        (row["style"], row["scale"], row["dx"], row["dy"]) if row["class_id"] else ()
    )
    return row["theme"], (r + c) % 2, label, row["class_id"], shape


class Sampler:
    def __init__(self, plan: Plan, root: Path):
        self.plan = plan
        self.root = root
        self.remaining = Counter(
            {
                (split, name): count
                for name, amount in plan.targets.items()
                for split, count in quotas(amount).items()
            }
        )
        self.games = set()
        self.positions = set()
        self.images = set()
        self.designs = set()
        self.rejections = Counter()
        self.sources = []
        self.samples = []
        self.elapsed = 0.0
        self.peak = 0.0

    def accept(self, rows: list[dict]) -> None:
        for row in rows:
            self.remaining[row["split"], row["class_name"]] -= 1
            self.images.add(row["fingerprint"])
            self.designs.add(_design(row))
            self.samples.append(row)

    def remember(self, record: dict, restore: bool = False) -> None:
        source = record["source"]
        if source:
            self.games.add(source["game_id"])
            self.positions.add(source["position_id"])
            self.sources.append(source)
        if restore:
            for row in record["rows"]:
                rgb = io.image(io.sample_path(self.root, row))[:, :, ::-1]
                if fingerprint(rgb) != row["fingerprint"]:
                    raise ValueError("Damaged checkpoint image")
            self.accept(record["rows"])
        self.rejections.update(record["rejections"])
        self.elapsed += record["seconds"]
        self.peak = max(self.peak, record["rss"])

    def step(self, index: int) -> dict:
        start = perf_counter()
        split = split_for(index, self.plan.seed)
        rejections = Counter()
        rows = []
        source = None
        if any(n > 0 for (s, _), n in self.remaining.items() if s == split):
            pos = generate(index, self.plan.seed, self.plan.strategy)
            if pos["game_id"] in self.games or pos["position_id"] in self.positions:
                rejections["repeated_source"] += 64
            else:
                recipe = recipe_for(self.plan, index, split)
                source = dict(
                    pos,
                    attempt=index,
                    split=split,
                    recipe=asdict(recipe),
                    board_id=digest(pos["position_id"] + repr(recipe)),
                )
                self.select(source, rows, rejections)
        return dict(
            source=source,
            rows=rows,
            rejections=dict(rejections),
            seconds=perf_counter() - start,
            rss=psutil.Process().memory_info().rss,
        )

    def select(self, source: dict, rows: list[dict], rejections: Counter) -> None:
        grid, images, labels = labeled(checked(source["fen"]), source)
        order = list(range(64))
        Random(source["seed"]).shuffle(order)
        chosen = set()
        for i in order:
            item = labels[i]
            if self.remaining[source["split"], item.name] <= 0:
                rejections["quota"] += 1
                continue
            if item.id in chosen:
                rejections["same_board_class"] += 1
                continue
            rgb = images[i]
            value = fingerprint(rgb)
            if value in self.images:
                rejections["identical_rgb"] += 1
                continue
            row = sample_record(source, i, item, self.root.name, value)
            if row["coordinate"] != grid.squares[i].algebraic:
                raise ValueError("Coordinate disagreement")
            design = _design(row)
            if design and design in self.designs:
                rejections["repeat_flat_design"] += 1
                continue
            path = self.root / row["path"]
            if path.exists():
                if fingerprint(io.image(path)[:, :, ::-1]) != value:
                    raise ValueError("Conflicting unfinished sample")
            else:
                io.save_image(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            chosen.add(item.id)
            self.accept([row])
            rows.append(row)

    def finish(self, attempts: int) -> None:
        m = self.root / "manifests"
        io.write_rows(m / "sources.jsonl", self.sources)
        io.write_rows(m / "samples.jsonl", self.samples)
        io.write_csv(m / "samples.csv", self.samples)
        counts = len(self.samples)
        shortfall = {f"{s}/{k}": v for (s, k), v in self.remaining.items() if v}
        io.write(
            self.root / "reports" / "generation_statistics.json",
            dict(
                attempts=attempts,
                generated=counts + self.rejections.total(),
                accepted=counts,
                rejected=self.rejections.total(),
                reasons=dict(self.rejections),
                shortfall=shortfall,
                generation_seconds=self.elapsed,
                samples_per_second=counts / max(0.000001, self.elapsed),
                peak_sampled_rss_bytes=self.peak,
                estimated_bytes=estimate(self.plan),
            ),
        )


def build(output: Path, plan: Plan, *, resume: Path | None = None) -> Path:
    """Create a new version or resume a compatible, unfinished local generation."""
    if resume:
        root = resume
        if (
            not (root / ".progress.sqlite").is_file()
            or (root / "complete.json").exists()
            or plan_at(root).serialize() != plan.serialize()
        ):
            raise ValueError("Not a compatible unfinished dataset")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = output / f"chessvision_v1_{stamp}_{plan.profile}_{uuid4().hex[:8]}"
        root.mkdir(parents=True)
    print(
        f"Dataset {root} | estimate {estimate(plan) / 2**20:.1f} MiB",
        file=sys.stderr,
        flush=True,
    )
    if shutil.disk_usage(root).free < estimate(plan):
        raise OSError("Insufficient free space for requested dataset")
    m = root / "manifests"
    if not resume:
        io.write(m / "classes.json", registry())
        io.atomic(
            m / "dataset_config.yaml",
            yaml.safe_dump(config_for(plan, root.name), sort_keys=False).encode(),
        )
        (root / "reports").mkdir()
    state = Sampler(plan, root)
    journal = root / ".progress.sqlite"
    with closing(sqlite3.connect(journal)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, data TEXT)"
        )
        count = 0
        for index, data in db.execute("SELECT id,data FROM progress ORDER BY id"):
            if index != count:
                raise ValueError("Non-contiguous checkpoint")
            state.remember(json.loads(data), restore=True)
            count += 1
        for index in range(count, plan.limit):
            if not state.remaining.total():
                break
            rec = state.step(index)
            with db:
                db.execute(
                    "INSERT INTO progress VALUES (?,?)", (index, json.dumps(rec))
                )
            state.remember(rec)
            count += 1
            if count % 25 == 0 or count == 1:
                print(
                    f"Boards attempted: {count} | accepted: {len(state.samples)}",
                    file=sys.stderr,
                    flush=True,
                )
        state.finish(count)
    io.write(
        root / "complete.json",
        dict(
            version=root.name,
            samples=len(state.samples),
            sources=len(state.sources),
            attempts=count,
        ),
    )
    journal.unlink()
    return root
