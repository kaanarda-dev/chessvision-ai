"""Exact RGB fingerprints, source isolation and exploratory near matches."""

from collections import defaultdict
from hashlib import sha256

import cv2
import numpy as np


def fingerprint(rgb: np.ndarray) -> str:
    return sha256(rgb.tobytes()).hexdigest()


def descriptor(rgb: np.ndarray) -> tuple[int, np.ndarray]:
    """64-bit difference hash plus coarse RGB intensities."""
    small = cv2.resize(rgb, (9, 8), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    bits = np.packbits(gray[:, 1:] > gray[:, :-1])
    return int.from_bytes(bits.tobytes()), small.astype(np.int16)


def near_pairs(items: list[tuple]) -> dict:
    """Compare within a class, require <=2 hash bits and coarse RGB MAE <=6."""
    count = cross = 0
    examples = []
    buckets = defaultdict(list)
    for i, (name, split, sid, bits, small) in enumerate(items):
        seen = set()
        # Three disjoint bands guarantee at least one match with <=2 changed bits.
        for shift in (0, 22, 44):
            key = name, shift, (bits >> shift) & 0x3FFFFF
            seen.update(buckets[key])
            buckets[key].append(i)
        for j in sorted(seen):
            _, other, other_id, code, pixels = items[j]
            if (bits ^ code).bit_count() <= 2 and np.abs(small - pixels).mean() <= 6:
                count += 1
                cross += int(split != other)
                # Keep the whole pilot review queue, bound pathological full runs.
                if len(examples) < 10000:
                    examples.append([other_id, sid])
    return dict(
        near_candidates=count,
        near_cross_split=cross,
        review_pairs=examples,
        review_pairs_omitted=count - len(examples),
    )


def leakage(records: list[dict]) -> dict:
    groups = {
        key: {}
        for key in (
            "game_id",
            "position_id",
            "board_id",
            "fingerprint",
            "placement",
            "derived_from",
        )
    }
    counts = dict.fromkeys(groups, 0)
    duplicates = 0
    for sample in records:
        split = sample["split"]
        for key, owners in groups.items():
            if key == "placement":
                value = sample["fen"].split(" ")[0]
            elif key == "derived_from":
                value = sample.get(key, sample["sample_id"])
            else:
                value = sample[key]
            if key == "fingerprint" and value in owners:
                duplicates += 1
            if owners.setdefault(value, split) != split:
                counts[key] += 1
    return dict(
        cross_split=counts,
        exact_duplicates=duplicates,
        isolated=not any(counts.values()),
    )
