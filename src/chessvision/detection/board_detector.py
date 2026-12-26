"""Stateless localization. All reported geometry is relative to the input frame."""

from time import perf_counter

from chessvision.processing.image_converter import Image, validate

from .candidate_generator import proposals
from .confidence import confidence
from .grid_validator import measure, refine
from .models import Box, Candidate, DetectionConfig, DetectionResult, translate


class BoardDetector:
    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()

    def detect(
        self, frame: Image, *, search: Box | None = None, cached: Box | None = None
    ) -> DetectionResult:
        """Search the full image, a local area, or validate a single cached box."""
        start = perf_counter()
        validate(frame, (3,))
        h, w = frame.shape[:2]
        if cached is not None and search is not None:
            raise ValueError("Specify either cached or search bounds")
        for box in (search, cached):
            if box is not None:
                x, y, bw, bh = box
                if (
                    any(type(v) is not int for v in box)
                    or min(x, y) < 0
                    or min(bw, bh) < self.config.min_size
                    or x + bw > w
                    or y + bh > h
                ):
                    raise ValueError("Invalid detector bounds")
        if cached:
            if max(bw, bh) > (self.config.max_size or min(w, h)) or abs(
                bw - bh
            ) > self.config.aspect_tolerance * max(bw, bh):
                raise ValueError("Invalid cached board geometry")
            choices = [(cached, "validation")]
        elif search:
            x, y, bw, bh = search
            choices = [
                (translate(b, x, y), "local-" + method)
                for b, method in proposals(frame[y : y + bh, x : x + bw], self.config)
            ]
        else:
            choices = proposals(frame, self.config)
        candidates = []
        for bounds, method in choices:
            scores = measure(frame, bounds, self.config)
            if (
                not cached
                and scores["alternating"] >= 0.65
                and scores["boundary"] >= 0.5
                and scores["grid"] < 0.94
            ):
                fitted = refine(frame, bounds)
                w1, h1 = fitted[2:]
                if (
                    min(w1, h1) >= self.config.min_size
                    and max(w1, h1) <= (self.config.max_size or min(w, h))
                    and abs(w1 - h1) <= self.config.aspect_tolerance * max(w1, h1)
                ):
                    improved = measure(frame, fitted, self.config)
                    if improved["grid"] > scores["grid"]:
                        bounds, scores = fitted, improved
            value, reason = confidence(scores, self.config, tracking=cached is not None)
            candidates.append(Candidate(bounds, method, value, scores, reason))
        best = max(
            candidates,
            key=lambda c: (c.reason is None, c.score, c.box[2]),
            default=None,
        )
        return DetectionResult(
            best.box if best and not best.reason else None,
            best.score if best else 0.0,
            (perf_counter() - start) * 1000,
            best.method if best else "search",
            best.scores if best else {},
            best.reason if best else "no geometric candidate",
            tuple(candidates),
        )
