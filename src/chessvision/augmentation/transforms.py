"""Sample bounded parameters, then compose in a fixed physical order."""

from .degradation import degrade
from .geometric import warp
from .models import DEGRADE, GEOMETRY, OPS, PHOTO
from .photometric import adjust, highlight

TINTS = {
    "selected": (141, 205, 248),
    "last_move": (255, 232, 75),
    "board": (147, 207, 149),
}


def compose(image, mask, cfg, rng):
    chosen = [
        k
        for k in OPS
        if rng.random() < cfg.probabilities.get(k, 0)
        and (k != "rotation" or cfg.degrees > 0)
    ]
    rng.shuffle(chosen)
    todo = set()
    skipped = []
    for key in chosen:
        if len(todo) >= cfg.limit:
            break
        if key == "highlight" and mask is None:
            skipped.append("highlight: no mask")
            continue
        if key in DEGRADE and len(todo.intersection(DEGRADE)) >= cfg.max_degradations:
            continue
        if (key == "crop" and todo.intersection(("move", "scale"))) or (
            key in ("move", "scale") and "crop" in todo
        ):
            continue
        todo.add(key)
    params = {}
    out = image.copy()
    retention = None
    if "highlight" in todo:
        tint = str(rng.choice(list(TINTS)))
        alpha = rng.uniform(0.06, 0.21)
        out = highlight(out, mask, TINTS[tint], alpha)
        params["highlight"] = (tint, alpha)
    if todo.intersection(GEOMETRY):
        dx = dy = 0
        scale = 1.0
        angle = 0.0
        if "crop" in todo:
            # Simulate trimming one pixel on each of two adjacent edges.
            scale = 64 / 63
            dx, dy = (float(rng.choice([-1, 1])) * scale / 2 for _ in range(2))
            params["crop"] = (dx, dy, scale)
        if "move" in todo:
            dx, dy = map(int, rng.integers(-cfg.shift, cfg.shift + 1, size=2))
            params["move"] = (dx, dy)
        if "scale" in todo:
            scale = rng.uniform(1 - cfg.zoom, 1 + cfg.zoom)
            params["scale"] = scale
        if "rotation" in todo:
            angle = rng.uniform(-cfg.degrees, cfg.degrees)
            params["rotation"] = angle
        out, mask, retention = warp(out, mask, dx, dy, scale, angle)
    for key in PHOTO:
        if key in todo:
            value = (
                rng.uniform(-cfg.hue, cfg.hue)
                if key == "hue"
                else 1 + rng.uniform(-0.15, 0.15) * cfg.strength
            )
            out = adjust(out, key, value)
            params[key] = value
    for key in DEGRADE:
        if key not in todo:
            continue
        if key == "blur":
            value = rng.uniform(0.45, 0.95)
        elif key == "noise":
            value = rng.uniform(0, cfg.noise)
        elif key == "resolution":
            value = (
                int(rng.integers(cfg.min_size, 65)),
                str(rng.choice(["linear", "cubic"])),
            )
        else:
            value = int(rng.integers(cfg.min_quality, 101))
        out = degrade(out, key, value, rng)
        params[key] = value
    return out, params, mask, retention, tuple(skipped)
