"""Matched four-domain board dataset, frozen before any model sees it."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from random import Random
from uuid import uuid4

import cv2
import numpy as np

from chessvision import __version__
from chessvision.dataset import manifest as io
from chessvision.dataset.board_renderer import render
from chessvision.dataset.classes import CLASSES, registry
from chessvision.dataset.deduplication import fingerprint
from chessvision.dataset.labeler import labeled
from chessvision.dataset.models import RESOLUTIONS, Recipe
from chessvision.dataset.piece_assets import STYLES
from chessvision.dataset.position_generator import digest, generate, replay
from chessvision.dataset.themes import THEMES
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.square_processor import batch

from . import artwork

VERSION = "styles_v1"
SEED = 820
DOMAINS = dict(
    D1=("known", "known"),
    D2=("unseen", "known"),
    D3=("known", "unseen"),
    D4=("unseen", "unseen"),
)
CATEGORIES = ("opening", "middlegame", "endgame", "sparse")
POSITIONS = 200
WORKERS = 4


def default_evaluations() -> Path:
    """Next to the datasets, so outside a synced project folder."""
    return io.default_root().parent / "evaluations"


def used_sources(roots: list[Path]) -> tuple[set, set, list[dict]]:
    """Read manifests only. Images of earlier datasets are never opened."""
    games, positions, checked = set(), set(), []
    for root in roots:
        path = root / "manifests/sources.jsonl"
        records = io.rows(path)
        games |= {r["game_id"] for r in records}
        positions |= {r["position_id"] for r in records}
        checked.append(
            dict(
                dataset=root.name,
                sources=len(records),
                manifest_sha256=sha256(path.read_bytes()).hexdigest(),
            )
        )
    return games, positions, checked


def select_positions(seed: int, count: int, games: set, positions: set) -> list[dict]:
    """Equal category quotas. Every position comes from its own new game."""
    if count % 4 or count < 4:
        raise ValueError("The number of positions must be a multiple of four")
    quota = count // 4
    found = {c: [] for c in CATEGORIES}
    games, positions = set(games), set(positions)
    for index in range(60 * count + 200):
        if all(len(v) == quota for v in found.values()):
            break
        source = generate(index, seed)
        chosen = found.get(source["category"])
        if (
            chosen is None
            or len(chosen) == quota
            or source["game_id"] in games
            or source["position_id"] in positions
        ):
            continue
        games.add(source["game_id"])
        positions.add(source["position_id"])
        chosen.append(dict(source, attempt=index))
    else:
        raise ValueError("Not enough new positions for the requested quotas")
    return [s for c in CATEGORIES for s in found[c]]


def _balanced(rng: Random, values, n: int) -> list:
    result = [values[i % len(values)] for i in range(n)]
    rng.shuffle(result)
    return result


def design(seed: int, count: int) -> list[dict]:
    """Rendering plan. All four domains of a position share one row.

    With 200 rows each pair of a style and a theme occurs equally often in
    every domain, and each category contains the same mixture.
    """
    rng = Random(f"{seed}:design")
    known_themes, new_themes = tuple(THEMES), tuple(artwork.NEW_THEMES)
    rows = []
    for i in range(count):
        a, b, block = i % 5, i // 5 % 5, i // 25
        rows.append(
            dict(
                known_style=STYLES[a],
                unseen_style=artwork.NEW_STYLES[b],
                unseen_theme=new_themes[(a + b + block) % 5],
                known_theme=known_themes[(a + 2 * b + block) % 5 + 5 * (block % 2)],
            )
        )
    quota = count // 4
    plan = []
    for c in range(4):
        part = rows[c * quota : (c + 1) * quota]
        rng.shuffle(part)
        orientations = _balanced(rng, ("white", "black"), quota)
        resolutions = _balanced(rng, RESOLUTIONS, quota)
        for row, orientation, resolution in zip(
            part, orientations, resolutions, strict=True
        ):
            # Nuisance values follow the training distribution of recipe_for.
            shared = dict(
                resolution=resolution,
                orientation=orientation,
                border=rng.choice((0, 0, 6, 12)),
                labels=rng.random() < 0.3,
                scale=rng.choice((0.78, 0.84, 0.90, 0.96)),
                dx=rng.choice((-0.03, 0, 0.03)),
                dy=rng.choice((-0.03, 0, 0.03)),
                material_seed=rng.randrange(2**31),
            )
            plan.append(dict(row, shared=shared))
    return plan


def recipe(row: dict, domain: str) -> Recipe:
    style, theme = DOMAINS[domain]
    return Recipe(
        theme=row[f"{theme}_theme"], style=row[f"{style}_style"], **row["shared"]
    )


def sheet(squares: np.ndarray) -> np.ndarray:
    """Lossless 512x512 mosaic of the 64 model inputs in visual order."""
    return squares.reshape(8, 8, 64, 64, 3).swapaxes(1, 2).reshape(512, 512, 3)


def unsheet(image: np.ndarray) -> np.ndarray:
    return image.reshape(8, 64, 8, 64, 3).swapaxes(1, 2).reshape(64, 64, 64, 3)


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def signature(root: Path, files: dict[str, str]) -> str:
    """One value for all manifests and all image bytes."""
    total = sha256()
    for name in ("positions.jsonl", "boards.jsonl", "squares.jsonl"):
        total.update(name.encode() + (root / "manifests" / name).read_bytes())
    for name, value in sorted(files.items()):
        total.update(f"{name}|{value}\n".encode())
    return total.hexdigest()


def _hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for folder in ("boards", "squares")
        for path in sorted((root / folder).rglob("*.png"))
    }


def summarize(positions, boards, squares, known_images: dict) -> dict:
    """Count sources and unique images, so repeated squares stay visible."""
    domains = {}
    for domain in DOMAINS:
        own = [b for b in boards if b["domain"] == domain]
        items = [s for s in squares if s["domain"] == domain]
        pieces = [s for s in items if s["class_id"]]
        seen = [s for s in items if s["fingerprint"] in known_images]
        domains[domain] = dict(
            boards=len(own),
            squares=len(items),
            occupied=len(pieces),
            unique_images=len({s["fingerprint"] for s in items}),
            unique_piece_images=len({s["fingerprint"] for s in pieces}),
            identical_to_earlier_dataset=len(seen),
            identical_pieces=sum(s["class_id"] > 0 for s in seen),
            identical_to_training_split=sum(
                "train" in known_images[s["fingerprint"]] for s in seen
            ),
            styles=dict(sorted(Counter(b["recipe"]["style"] for b in own).items())),
            themes=dict(sorted(Counter(b["recipe"]["theme"] for b in own).items())),
        )
    first = [s for s in squares if s["domain"] == "D1"]
    counts = Counter(s["class_name"] for s in first)
    shared = [b["recipe"] for b in boards if b["domain"] == "D1"]
    return dict(
        positions=len(positions),
        source_games=len({p["game_id"] for p in positions}),
        unique_positions=len({p["position_id"] for p in positions}),
        boards=len(boards),
        squares=len(squares),
        unique_images=len({s["fingerprint"] for s in squares}),
        classes_per_domain={c.name: counts[c.name] for c in CLASSES},
        categories=dict(Counter(p["category"] for p in positions)),
        crowded=sum(p["crowded"] for p in positions),
        promotions=sum(p["promotion"] for p in positions),
        orientations=dict(Counter(r["orientation"] for r in shared)),
        resolutions=dict(sorted(Counter(r["resolution"] for r in shared).items())),
        domains=domains,
    )


def _render_pair(root: Path, source: dict, row: dict) -> tuple[list, list]:
    """Write the four matched boards of one position."""
    pair, boards, squares = source["pair_id"], [], []
    board = replay(source)
    for domain in DOMAINS:
        config = recipe(row, domain)
        name = f"{domain}_{pair}"
        grid, rgb, labels = labeled(
            board, dict(recipe=asdict(config), board_id=name), artwork.Artwork
        )
        view = render(board, config, artwork.Artwork)
        io.save_image(root / f"boards/{domain}/{pair}.png", view.image)
        io.save_image(
            root / f"squares/{domain}/{pair}.png",
            cv2.cvtColor(sheet(rgb), cv2.COLOR_RGB2BGR),
        )
        boards.append(
            dict(
                board_id=name,
                pair_id=pair,
                domain=domain,
                game_id=source["game_id"],
                position_id=source["position_id"],
                fen=source["fen"],
                category=source["category"],
                box=list(view.box),
                recipe=asdict(config),
            )
        )
        for index, (square, item) in enumerate(zip(grid.squares, labels, strict=True)):
            squares.append(
                dict(
                    sample_id=f"{name}_{square.algebraic}",
                    pair_id=f"{pair}_{square.algebraic}",
                    board_id=name,
                    domain=domain,
                    index=index,
                    coordinate=square.algebraic,
                    class_id=item.id,
                    class_name=item.name,
                    fingerprint=fingerprint(rgb[index]),
                )
            )
    return boards, squares


def build(output: Path, seed=SEED, count=POSITIONS, exclude: list[Path] = ()) -> Path:
    """Render into a temporary folder, freeze, then publish with one rename."""
    games, used, checked = used_sources(list(exclude))
    sources = select_positions(seed, count, games, used)
    known_images: dict[str, set] = {}
    for root in exclude:
        for r in io.rows(root / "manifests/samples.jsonl"):
            known_images.setdefault(r["fingerprint"], set()).add(r["split"])
    plan = design(seed, count)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent = output / "datasets"
    temp = parent / f".partial_{stamp}_{uuid4().hex[:8]}"
    positions = [dict(s, pair_id=f"P{i:03d}") for i, s in enumerate(sources)]
    boards, squares = [], []
    with ThreadPoolExecutor(WORKERS) as pool:
        # map keeps the order, so manifests do not depend on thread timing.
        for own, items in pool.map(
            lambda p: _render_pair(temp, *p), zip(positions, plan, strict=True)
        ):
            boards += own
            squares += items
    for name, records in (
        ("positions", positions),
        ("boards", boards),
        ("squares", squares),
    ):
        (temp / "manifests").mkdir(parents=True, exist_ok=True)
        io.write_rows(temp / f"manifests/{name}.jsonl", records)
    io.write(
        temp / "reports/summary.json",
        summarize(positions, boards, squares, known_images),
    )
    files = _hashes(temp)
    io.write(temp / "manifests/files.json", files)
    value = signature(temp, files)
    version = f"{VERSION}_{stamp}_{value[:8]}"
    io.write(
        temp / "frozen.json",
        dict(
            version=version,
            frozen_at=datetime.now().isoformat(timespec="seconds"),
            seed=seed,
            positions=count,
            signature=value,
            artwork_sha256=artwork.fingerprint(),
            excluded=checked,
            classes=registry(),
            domains={k: dict(style=v[0], theme=v[1]) for k, v in DOMAINS.items()},
            chessvision=__version__,
            opencv=cv2.__version__,
            numpy=np.__version__,
        ),
    )
    final = parent / version
    temp.replace(final)
    return final


def datasets(output: Path) -> list[Path]:
    return sorted(p.parent for p in (output / "datasets").glob("*/frozen.json"))


def open_frozen(root: Path) -> dict:
    """Refuse a dataset whose bytes changed after it was frozen."""
    if not (root / "frozen.json").is_file():
        raise ValueError(f"Not a frozen evaluation dataset: {root}")
    info = io.read(root / "frozen.json")
    files = _hashes(root)
    if files != io.read(root / "manifests/files.json"):
        raise ValueError("Evaluation images changed after the dataset was frozen")
    if signature(root, files) != info["signature"]:
        raise ValueError("Evaluation manifests changed after the dataset was frozen")
    return info


def load(root: Path, domain: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """RGB inputs (boards, 64, 64, 64, 3), labels (boards, 64) and board rows."""
    boards = [
        b for b in io.rows(root / "manifests/boards.jsonl") if b["domain"] == domain
    ]
    labels = {b["board_id"]: [0] * 64 for b in boards}
    for s in io.rows(root / "manifests/squares.jsonl"):
        if s["domain"] == domain:
            labels[s["board_id"]][s["index"]] = s["class_id"]
    images = np.stack(
        [
            unsheet(read_rgb(root / f"squares/{domain}/{b['pair_id']}.png"))
            for b in boards
        ]
    )
    return images, np.array([labels[b["board_id"]] for b in boards]), boards


def _check_pair(root: Path, source: dict, matched: dict, by_board: dict) -> None:
    position = replay(source)
    if set(matched) != set(DOMAINS):
        raise ValueError("A position is missing in one domain")
    shared, truths = set(), set()
    for domain, b in matched.items():
        r = Recipe(**b["recipe"])
        known = (r.style in STYLES, r.theme in THEMES)
        if known != tuple(kind == "known" for kind in DOMAINS[domain]):
            raise ValueError("Style or theme belongs to another domain")
        rest = {k: v for k, v in b["recipe"].items() if k not in ("style", "theme")}
        shared.add(tuple(sorted(rest.items())))
        image = cv2.cvtColor(
            read_rgb(root / f"boards/{domain}/{b['pair_id']}.png"),
            cv2.COLOR_RGB2BGR,
        )
        grid = GridExtractor(GridConfig(orientation=r.orientation)).extract(
            image, tuple(b["box"]), frame_id=b["board_id"]
        )
        stored = unsheet(read_rgb(root / f"squares/{domain}/{b['pair_id']}.png"))
        if not np.array_equal(batch(grid, mode="rgb"), stored):
            raise ValueError("Model inputs do not come from the stored board")
        _, again, labels = labeled(
            position,
            dict(recipe=b["recipe"], board_id=b["board_id"]),
            artwork.Artwork,
        )
        rows = by_board[b["board_id"]]
        if not np.array_equal(again, stored) or [x.id for x in labels] != [
            s["class_id"] for s in rows
        ]:
            raise ValueError("Labels or pixels are not reproducible")
        truths.add(tuple(s["class_id"] for s in rows))
    if len(shared) != 1 or len(truths) != 1:
        raise ValueError("Matched boards differ in more than style and theme")


def validate(root: Path, exclude: list[Path] = ()) -> dict:
    """Re-derive labels, geometry, matching and isolation from stored files."""
    info = open_frozen(root)
    positions = io.rows(root / "manifests/positions.jsonl")
    boards = io.rows(root / "manifests/boards.jsonl")
    squares = io.rows(root / "manifests/squares.jsonl")
    games, used, _ = used_sources(list(exclude))
    if len({p["position_id"] for p in positions}) != len(positions) or len(
        {p["game_id"] for p in positions}
    ) != len(positions):
        raise ValueError("Source games or positions repeat")
    if any(p["position_id"] in used or p["game_id"] in games for p in positions):
        raise ValueError("A source position was already used in an earlier dataset")
    if len(boards) != 4 * len(positions) or len(squares) != 64 * len(boards):
        raise ValueError("Board or square count mismatch")
    if info["artwork_sha256"] != artwork.fingerprint():
        raise ValueError("Artwork changed after the dataset was frozen")
    grouped: dict[str, dict] = {}
    for b in boards:
        grouped.setdefault(b["pair_id"], {})[b["domain"]] = b
    by_board: dict[str, list] = {}
    for s in squares:
        by_board.setdefault(s["board_id"], []).append(s)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(
            pool.map(
                lambda p: _check_pair(root, p, grouped[p["pair_id"]], by_board),
                positions,
            )
        )
    return dict(
        verified=True,
        version=info["version"],
        signature=info["signature"],
        positions=len(positions),
        boards=len(boards),
        squares=len(squares),
        excluded_positions=len(used),
        position_overlap=0,
        game_overlap=0,
        position_ids_sha256=digest("".join(p["position_id"] for p in positions)),
    )
