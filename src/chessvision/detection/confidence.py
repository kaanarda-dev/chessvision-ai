"""Heuristic evidence scores, not calibrated probabilities."""

from .models import DetectionConfig


def confidence(
    scores: dict[str, float], cfg: DetectionConfig, *, tracking: bool = False
) -> tuple[float, str | None]:
    """Hard gates prevent a strong shape prior masking absent pattern evidence."""
    score = sum(scores[k] * v for k, v in cfg.weights.items()) / sum(
        cfg.weights.values()
    )
    for key, minimum in (
        ("alternating", 0.68),
        ("grid", 0.57),
        ("periodicity", 0.70),
        ("boundary", 0.50),
    ):
        if scores[key] < minimum:
            return score, f"insufficient {key} evidence"
    if score < cfg.rejection:
        return score, "below rejection threshold"
    if not tracking and score < cfg.acceptance:
        return score, "below acceptance threshold"
    return score, None
