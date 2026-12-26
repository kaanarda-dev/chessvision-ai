"""Isolated forensic review. No training choices are derived from these pairs."""

from collections import Counter

import cv2
import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.statistics import panel
from chessvision.visualization.render import MINT, MUTED, label

from .audit import destination, verified
from .masks import coverage


def classify(a, b, left, right):
    ma, mb = coverage(a), coverage(b)
    occupied = bool(a["class_id"])
    same_source = (
        any(a[k] == b[k] for k in ("game_id", "position_id", "board_id", "fingerprint"))
        or a["fen"].split()[0] == b["fen"].split()[0]
    )
    same_shape = occupied and np.array_equal(ma, mb)
    same_art = occupied and a["asset"] == b["asset"] and a["class_id"] == b["class_id"]
    bg = (ma == 0) & (mb == 0)
    same_bg = np.array_equal(left[bg], right[bg])
    delta = cv2.absdiff(left, right)
    if same_source or not delta.any():
        reason = "source_or_duplicate"
    elif not occupied:
        reason = (
            "flat_or_coordinates"
            if a["theme"] in ("garden", "harbor") and (a["theme"] == b["theme"])
            else "similar_background"
        )
    elif same_art:
        reason = "same_silhouette" if same_shape else "artwork_variant"
    else:
        reason = "unresolved"
    return dict(
        first=a["sample_id"],
        second=b["sample_id"],
        class_name=a["class_name"],
        split_a=a["split"],
        split_b=b["split"],
        theme_a=a["theme"],
        theme_b=b["theme"],
        style_a=a["style"],
        style_b=b["style"],
        same_asset=same_art,
        same_mask=same_shape,
        identical_visible_background=same_bg,
        same_source=same_source,
        mae=float(delta.mean()),
        background_mae=float(delta[bg].mean()),
        reason=reason,
    )


def compare(root, output):
    verified(root, output)
    folder = destination(root, output) / "audit"
    records = {r["sample_id"]: r for r in io.rows(root / "manifests/samples.jsonl")}
    leakage = io.read(folder / "leakage_report.json")
    pairs = [
        (records[x], records[y])
        for x, y in leakage["review_pairs"]
        if records[x]["split"] != records[y]["split"]
    ]
    pairs.sort(key=lambda p: (not p[0]["class_id"], p[0]["class_id"]))
    results = []
    for i, (a, b) in enumerate(pairs):
        slot = i % 24
        if not slot:
            sheet = panel(868, 1056)
            label(
                sheet, "SOURCE AUDIT   /   A   B   |difference| x 4", 18, 33, 0.68, MINT
            )
            label(sheet, "Sheet " + str(i // 24 + 1), 914, 32, 0.6, MUTED)
        left, right = (io.image(io.sample_path(root, row)) for row in (a, b))
        result = classify(a, b, left, right)
        results.append(result)
        y, x = 52 + slot // 4 * 135, 16 + slot % 4 * 262
        label(sheet, f"{i + 1:03}  {a['class_name']}  {a['style']}", x, y + 14, 0.42)
        diff = cv2.convertScaleAbs(cv2.absdiff(left, right), alpha=4)
        for j, img in enumerate((left, right, diff)):
            u = x + j * 80
            sheet[y + 21 : y + 93, u : u + 72] = cv2.resize(img, (72, 72))
        label(
            sheet,
            f"{a['split'][:3]} / {b['split'][:3]}   {result['reason']}",
            x,
            y + 112,
            0.39,
            MUTED,
        )
        if slot == 23 or i == len(pairs) - 1:
            io.save_image(folder / f"pairs_{i // 24 + 1:02}.png", sheet)
    summary = dict(
        reviewed=len(results),
        unlisted=leakage["near_cross_split"] - len(results),
        reasons=dict(Counter(r["reason"] for r in results)),
        occupied=sum(bool(a["class_id"]) for a, b in pairs),
        matching_background=sum(r["identical_visible_background"] for r in results),
        matching_source=sum(r["same_source"] for r in results),
    )
    io.write_csv(folder / "pairs.csv", results)
    io.write(folder / "comparison.json", dict(**summary, pairs=results))
    return summary
