"""Local, reproducible visual reports. No dataset photos are copied at full size."""

from pathlib import Path

import cv2
import numpy as np

from chessvision.processing.image_converter import Image
from chessvision.visualization.render import INK, MINT, MUTED, PANEL, WHITE, label

from . import manifest as io
from .classes import CLASSES
from .piece_assets import STYLES


def panel(h: int, w: int) -> Image:
    return np.full((h, w, 3), INK, np.uint8)


def preview(root: Path, row: dict, size: int) -> Image:
    return cv2.resize(
        io.image(io.sample_path(root, row)),
        (size, size),
        interpolation=cv2.INTER_NEAREST if size > 64 else cv2.INTER_AREA,
    )


def representative(rows: list[dict], n: int) -> list[dict]:
    """Show varied classes when browsing, then cover different styles and themes."""
    picked = []
    for key in ("class_name", "style", "theme", "sample_id"):
        seen = {r[key] for r in picked}
        for row in rows:
            if row[key] not in seen and row not in picked:
                picked.append(row)
                seen.add(row[key])
                if len(picked) == n:
                    return picked
    return picked


def bars(counts: dict, title: str) -> Image:
    card = panel(108 + 38 * len(counts), 820)
    label(card, title, 28, 44, 0.78, MINT, 2)
    label(card, "CHESSVISION    /    SYNTHETIC", 538, 44, 0.46, MUTED)
    for i, (key, n) in enumerate(counts.items()):
        y = 94 + 38 * i
        label(card, str(key), 28, y, 0.54, WHITE)
        cv2.rectangle(card, (212, y - 14), (714, y), PANEL, -1)
        width = round(502 * n / max(counts.values()))
        cv2.rectangle(card, (212, y - 14), (212 + width, y), MINT, -1)
        label(card, str(n), 738, y, 0.54, WHITE)
    return card


def reports(root: Path) -> dict:
    """Create a multi-style overview, class galleries and distribution charts."""
    r = root / "reports"
    summary = io.read(r / "summary.json")
    records = io.rows(root / "manifests" / "samples.jsonl")
    gallery = panel(932, 920)
    label(gallery, "ChessVision AI", 24, 45, 0.86, WHITE, 2)
    label(gallery, "13 CLASSES    /    PROCEDURAL ART", 490, 42, 0.56, MINT)
    for col, style in enumerate(STYLES):
        label(gallery, style.upper(), 245 + col * 136, 90, 0.48, MUTED)
    for item in CLASSES:
        rows = [row for row in records if row["class_id"] == item.id]
        y = 104 + item.id * 63
        label(gallery, f"{item.id:02}", 24, y + 34, 0.48, MINT)
        label(gallery, item.name, 69, y + 34, 0.56, WHITE)
        for j, style in enumerate(STYLES):
            hit = next((row for row in rows if row["style"] == style), None)
            if hit:
                x = 249 + j * 136
                gallery[y : y + 56, x : x + 56] = preview(root, hit, 56)
        card = panel(594, 810)
        label(card, f"{item.id:02}    /    {item.name}", 24, 44, 0.85, MINT, 2)
        label(card, f"{len(rows)} samples", 605, 44, 0.57, MUTED)
        for j, row in enumerate(representative(rows, 40)):
            x = 20 + (j % 8) * 97
            yy = 78 + (j // 8) * 101
            card[yy : yy + 78, x : x + 78] = preview(root, row, 78)
            label(
                card,
                row["coordinate"] + " " + row["split"][:3],
                x,
                yy + 94,
                0.42,
                MUTED,
            )
        io.save_image(root / "previews" / "class_samples" / f"{item.name}.png", card)
    io.save_image(root / "previews" / "contact_sheets" / "overview.png", gallery)
    for key in ("class_name", "split", "theme", "style"):
        io.save_image(r / f"{key}.png", bars(summary["counts"][key], key.upper()))
    summary["storage_bytes"] = sum(
        p.stat().st_size
        for p in root.rglob("*")
        if p.is_file() and p != r / "summary.json"
    )
    # Include the summary itself, allowing for the decimal length of the size.
    other = summary["storage_bytes"]
    for _ in range(3):
        io.write(r / "summary.json", summary)
        summary["storage_bytes"] = other + (r / "summary.json").stat().st_size
    return summary
