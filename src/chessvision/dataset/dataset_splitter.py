"""Preassign whole games, then exclude repeated placements across all streams."""

from random import Random

from .models import SPLITS


def split_for(index: int, seed: int) -> str:
    block, slot = divmod(index, 20)
    order = [SPLITS[0]] * 14 + [SPLITS[1]] * 3 + [SPLITS[2]] * 3
    Random(f"{seed}:split:{block}").shuffle(order)
    return order[slot]


def quotas(target: int) -> dict[str, int]:
    val = round(0.15 * target)
    return dict(zip(SPLITS, (target - 2 * val, val, val), strict=True))
