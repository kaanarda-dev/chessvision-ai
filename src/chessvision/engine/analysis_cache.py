"""A bounded memory of finished analyses."""

from collections import OrderedDict
from dataclasses import replace
from threading import Lock

from .analysis_result import AnalysisRequest, AnalysisResult
from .engine_config import EngineSettings


def cache_key(request: AnalysisRequest, engine: str, settings: EngineSettings) -> tuple:
    """Everything that can change the answer. No search replaces a deeper one.

    Scores are always stored from White's side, so the shown side is no part.
    The preset name is left out, because only the limits themselves count.
    """
    limits = request.limits
    return (
        engine,
        settings.threads,
        settings.hash_mb,
        settings.show_wdl,
        (limits.depth, limits.time_ms, limits.nodes, limits.multipv, limits.cap_ms),
        request.position.key,
    )


class AnalysisCache:
    """Least recently used entries leave first."""

    def __init__(self, size: int):
        self.size, self.hits, self.misses = size, 0, 0
        self._items: OrderedDict[tuple, AnalysisResult] = OrderedDict()
        self._lock = Lock()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def hit_rate(self) -> float | None:
        total = self.hits + self.misses
        return self.hits / total if total else None

    def get(self, key: tuple, request: AnalysisRequest) -> AnalysisResult | None:
        with self._lock:
            found = self._items.get(key)
            if found is None:
                self.misses += 1
                return None
            self.hits += 1
            self._items.move_to_end(key)
        return replace(found, request=request, cached=True)

    def put(self, key: tuple, result: AnalysisResult) -> None:
        if not self.size or not result.final or not result.lines:
            return
        with self._lock:
            self._items[key] = result
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            count = len(self._items)
            self._items.clear()
            self.hits = self.misses = 0
        return count
