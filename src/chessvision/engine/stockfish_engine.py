"""One UCI engine process, spoken to through python-chess."""

import logging
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from typing import Protocol

import chess
import chess.engine

from .analysis_result import EngineIdentity
from .engine_config import EngineSettings, SearchLimits

# Harmless "info string" lines would be reported as warnings.
logging.getLogger("chess.engine").setLevel(logging.ERROR)
# Killing the process cancels the pending answer of python-chess.
FAILURES = (TimeoutError, CancelledError, chess.engine.EngineError)


class EngineFailure(RuntimeError):
    """The process could not start, stopped answering or ended by itself."""


class Engine(Protocol):
    """What the analysis service needs. Another engine only has to offer this."""

    identity: EngineIdentity
    pid: int | None

    def start(self) -> None: ...

    def configure(self, settings: EngineSettings) -> None: ...

    def search(
        self, board: chess.Board, limits: SearchLimits, wanted: Callable[[], bool]
    ) -> Iterator[dict]: ...

    def stop(self) -> None: ...

    def kill(self) -> None: ...

    def close(self) -> None: ...


def _describe(option: chess.engine.Option) -> str:
    if option.type == "spin":
        return f"{option.default}   ({option.min} to {option.max})"
    if option.type == "button":
        return "button"
    text = str(option.default)
    return "-" if text in ("", "<empty>", "None") else text


class UciEngine:
    """start(), configure(), search() and close() belong to one thread.

    stop() and kill() may be called by any thread.
    """

    def __init__(self, command: str | list[str], settings: EngineSettings, release=""):
        self.command, self.settings, self.release = command, settings, release
        self.identity = EngineIdentity()
        self._engine: chess.engine.SimpleEngine | None = None
        self._search: chess.engine.SimpleAnalysisResult | None = None

    @property
    def pid(self) -> int | None:
        return self._engine.transport.get_pid() if self._engine else None

    def start(self) -> None:
        flags = {}
        if sys.platform == "win32":
            # Recognition and the window come first when the processor is busy.
            flags["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            )
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(
                self.command,
                timeout=self.settings.startup_s,
                stderr=subprocess.DEVNULL,
                **flags,
            )
            options = dict(self._engine.options)
            names = dict(self._engine.id)
            self.identity = EngineIdentity(
                names.get("name", "unknown engine"),
                names.get("author", ""),
                self.release,
                str(options["EvalFile"].default) if "EvalFile" in options else "",
                {name: _describe(o) for name, o in options.items()},
                {n: (o.min, o.max) for n, o in options.items() if o.type == "spin"},
            )
            self._engine.timeout = self.settings.stop_s + 2
            self.configure(self.settings)
        except (OSError, *FAILURES) as exc:
            self.kill()
            # The exception text can hold a personal path, so only its kind.
            raise EngineFailure(
                f"The engine did not start ({type(exc).__name__})"
            ) from exc

    def configure(self, settings: EngineSettings) -> None:
        """Only options that this engine really has, within their limits."""
        self.settings = settings = settings.fitting(self.identity.ranges)
        wanted = {
            "Threads": settings.threads,
            "Hash": settings.hash_mb,
            "UCI_ShowWDL": settings.show_wdl,
        }
        if "Skill Level" in self.identity.ranges:
            wanted["Skill Level"] = self.identity.ranges["Skill Level"][1]
        known = {k: v for k, v in wanted.items() if k in self.identity.options}
        try:
            self._engine.configure(known)
            self._engine.ping()
        except FAILURES as exc:
            raise EngineFailure(
                f"The engine rejected its settings ({type(exc).__name__})"
            ) from exc

    def search(self, board, limits, wanted) -> Iterator[dict]:
        """Yields engine messages until the search ends or is stopped.

        python-chess sends the start position and every move, so the engine
        knows repetitions. A new start position clears the engine's memory.
        """
        lines = min(limits.multipv, self.identity.ranges.get("MultiPV", (1, 1))[1])
        limit = chess.engine.Limit(
            time=limits.seconds, depth=limits.depth, nodes=limits.nodes
        )
        try:
            self._search = self._engine.analysis(
                board, limit, multipv=lines, game=board.root().fen()
            )
            if not wanted():  # Cancelled while the search was being started.
                self._search.stop()
            yield from self._search
        except FAILURES as exc:
            raise EngineFailure(f"The engine failed ({type(exc).__name__})") from exc
        finally:
            self._search = None

    def stop(self) -> None:
        search = self._search
        if search is not None:
            try:
                search.stop()
            except chess.engine.EngineError:
                pass  # It has already ended.

    def kill(self) -> None:
        """Ends the process at once. A running search() then raises."""
        engine = self._engine
        if engine is not None:
            engine.close()

    def close(self) -> None:
        engine, self._engine = self._engine, None
        if engine is None:
            return
        try:
            engine.quit()  # The engine ends by itself.
        except FAILURES:
            pass
        finally:
            engine.close()
