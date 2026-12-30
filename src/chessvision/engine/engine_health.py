"""Processor time and memory of the engine process."""

from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class Health:
    alive: bool = False
    cpu_cores: float = 0.0  # 1.0 is one fully used logical processor.
    memory_mib: float = 0.0


class HealthMonitor:
    def __init__(self):
        self._process: psutil.Process | None = None

    def sample(self, pid: int | None) -> Health:
        """Processor use since the previous call for the same process."""
        if pid is None:
            self._process = None
            return Health()
        try:
            if self._process is None or self._process.pid != pid:
                self._process = psutil.Process(pid)
            used = self._process.cpu_percent() / 100
            return Health(True, used, self._process.memory_info().rss / 2**20)
        except psutil.Error:
            self._process = None
            return Health()
