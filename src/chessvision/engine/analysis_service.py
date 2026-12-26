"""Runs one search at a time, away from capture, recognition and the window.

There is no queue: a new request replaces the waiting one and stops the
running one. A result is published only while its request is still wanted.
"""

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Condition, Thread
from time import perf_counter, time

from .analysis_cache import AnalysisCache, cache_key
from .analysis_result import AnalysisRequest, AnalysisResult, EngineIdentity
from .engine_config import EngineSettings, SearchLimits
from .engine_events import EngineEvent, EngineState
from .engine_health import Health, HealthMonitor
from .installation import NotInstalled, find
from .position import AnalysisPosition, claims, ending
from .principal_variation import Collector
from .stockfish_engine import Engine, EngineFailure, UciEngine

log = logging.getLogger("chessvision.engine")
TICK = 0.1
PUBLISH = 0.05  # Seconds between two intermediate results.
HEALTH = 0.5
MINUTE = 60.0


@dataclass(frozen=True)
class Status:
    """Immutable view of the service. The window reads nothing else."""

    state: EngineState = EngineState.STOPPED
    message: str = ""
    request: AnalysisRequest | None = None  # Newest one, None if none is wanted.
    result: AnalysisResult | None = None
    identity: EngineIdentity = EngineIdentity()
    settings: EngineSettings = EngineSettings()
    health: Health = Health()
    events: tuple[EngineEvent, ...] = ()
    pid: int | None = None
    searches: int = 0
    cancelled: int = 0
    cancel_ms: float | None = None  # Last stop until the engine was free.
    stale: int = 0  # Results that arrived too late and were dropped.
    restarts: int = 0


def installed_engine(settings: EngineSettings) -> Engine:
    found = find(settings.path)
    return UciEngine(str(found.path), settings, found.release)


class AnalysisService:
    def __init__(
        self,
        settings: EngineSettings | None = None,
        factory: Callable[[EngineSettings], Engine] = installed_engine,
    ):
        self.settings = settings or EngineSettings()
        self.cache = AnalysisCache(self.settings.cache_size)
        self._factory = factory
        self._ready = Condition()
        self._status = Status(settings=self.settings)
        self._events: deque[EngineEvent] = deque(maxlen=200)
        self._engine: Engine | None = None  # Only the worker replaces it.
        self._count = self._revision = 0
        self._position: tuple | None = None
        self._wanted: AnalysisRequest | None = None  # What the user looks at.
        self._pending: AnalysisRequest | None = None  # At most one.
        self._active: AnalysisRequest | None = None
        self._stopped_at: float | None = None
        self._deadline: float | None = None
        self._restart = self._configure = self._closed = False
        self._broken = False  # Stay in ERROR until the user restarts.
        self._starts: deque[float] = deque()
        self._worker: Thread | None = None

    @property
    def status(self) -> Status:
        return self._status

    # Called by the window. Nothing here waits for the engine.

    def open(self) -> None:
        """Start the process, but no search."""
        with self._ready:
            if self._worker is not None or self._closed:
                return
            self._set(EngineState.INITIALIZING)
            self._worker = Thread(target=self._run, name="engine", daemon=True)
            self._worker.start()
            Thread(target=self._watch, name="engine-watch", daemon=True).start()

    def request(self, position: AnalysisPosition, limits: SearchLimits) -> int:
        """Analyze this instead of everything asked before."""
        key = position.key  # Raises for illegal moves before anything changes.
        self.open()
        with self._ready:
            self._count += 1
            if key != self._position:
                self._position, self._revision = key, self._revision + 1
            new = AnalysisRequest(self._count, self._revision, position, limits)
            self._wanted = self._pending = new
            self._stop_active()
            old = self._status.result
            same = old is not None and old.request.position.key == key
            changes = dict(request=new, result=old if same else None)
            if self._status.state not in (
                EngineState.INITIALIZING, EngineState.RESTARTING,
                EngineState.NOT_INSTALLED, EngineState.ERROR,
            ):  # fmt: skip
                changes |= dict(state=EngineState.ANALYZING, message="")
            self._change(**changes)
            self._ready.notify_all()
            return new.id

    def cancel(self, state=EngineState.CANCELLED, message="", keep=False) -> None:
        """Stop. keep leaves the unfinished lines of this position readable."""
        with self._ready:
            self._wanted = self._pending = None
            self._stop_active()
            changes = dict(request=None)
            if not keep:
                changes["result"] = None
            if self._status.state not in (
                EngineState.INITIALIZING, EngineState.RESTARTING, EngineState.STOPPED,
                EngineState.NOT_INSTALLED, EngineState.ERROR,
            ):  # fmt: skip
                changes |= dict(state=state, message=message)
            if any(getattr(self._status, k) != v for k, v in changes.items()):
                self._change(**changes)

    def configure(self, settings: EngineSettings) -> None:
        """Threads, memory and defaults. Takes effect before the next search."""
        with self._ready:
            self.settings, self._configure = settings, True
            self._stop_active()
            self._change(settings=settings)
            self._ready.notify_all()

    def restart(self) -> None:
        self.open()
        with self._ready:
            self._restart, self._broken = True, False
            self._starts.clear()
            self._pending = self._pending or self._wanted
            self._stop_active()
            self._set(EngineState.RESTARTING)
            self._ready.notify_all()

    def clear_cache(self) -> int:
        count = self.cache.clear()
        with self._ready:
            self._note(f"Cache cleared, {count} entries")
        return count

    def wait(self, *states: EngineState, seconds: float = 30) -> Status:
        """For tools and tests. The window never calls this."""
        with self._ready:
            if not self._ready.wait_for(lambda: self._status.state in states, seconds):
                raise TimeoutError(f"The engine is still {self._status.state}")
            return self._status

    def close(self) -> None:
        with self._ready:
            if self._closed:
                return
            self._closed = True
            self._wanted = self._pending = None
            self._stop_active()
            self._ready.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(self.settings.stop_s + 4)
            if worker.is_alive() and (engine := self._engine) is not None:
                engine.kill()  # It ignored every polite request.
                worker.join(2)
        with self._ready:
            self._set(EngineState.STOPPED)

    # Helpers. The caller holds the lock.

    def _change(self, **values) -> None:
        self._status = replace(self._status, **values)
        self._ready.notify_all()

    def _set(self, state: EngineState, message="", **values) -> None:
        self._change(state=state, message=message, **values)

    def _note(self, text: str, failed=False) -> None:
        (log.warning if failed else log.info)("%s", text)
        self._events.append(EngineEvent(time(), text, failed))
        self._change(events=tuple(self._events))

    def _stop_active(self) -> None:
        if self._active is not None and self._stopped_at is None:
            self._stopped_at = perf_counter()
            if self._engine is not None:
                self._engine.stop()

    # Watch thread: a silent engine must not block the worker for ever.

    def _watch(self) -> None:
        monitor, due = HealthMonitor(), 0.0
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed, TICK)
                if self._closed:
                    return
                now, engine = perf_counter(), self._engine
                late = self._deadline is not None and now > self._deadline
                asked = self._stopped_at
                deaf = asked is not None and now - asked > self.settings.stop_s
                hung = self._active is not None and (late or deaf)
                if hung:
                    self._deadline = now + 5  # Not again in the next tick.
                    self._note("The engine does not answer and is closed", True)
            if hung and engine is not None:
                engine.kill()
            if now >= due:
                due = now + HEALTH
                pid = engine.pid if engine is not None else None
                health = monitor.sample(pid)
                with self._ready:
                    if not self._closed:
                        self._change(health=health, pid=pid if health.alive else None)

    # Worker thread. Only this thread starts, uses and closes the engine.

    def _run(self) -> None:
        self._start()
        while True:
            with self._ready:
                self._ready.wait_for(
                    lambda: (
                        self._closed
                        or self._restart
                        or (self._pending is not None and not self._broken)
                        or (self._configure and self._engine is not None)
                    )
                )
                if self._closed:
                    break
                restart, self._restart = self._restart, False
                configure, self._configure = self._configure, False
                request = None
                if not restart and not configure:
                    request, self._pending = self._pending, None
                    self._active, self._stopped_at = request, None
            try:
                if restart:
                    self._start(again=True)
                elif configure:
                    self._apply()
                else:
                    self._analyze(request)
            except EngineFailure as exc:
                self._recover(request, str(exc))
            except Exception:  # A defect here must not end the window.
                log.exception("Analysis failed")
                self._recover(None, "Internal error, see the log")
            finally:
                with self._ready:
                    self._active = self._deadline = self._stopped_at = None
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def _start(self, again=False) -> bool:
        old, self._engine = self._engine, None
        if old is not None:
            old.close()
        with self._ready:
            self._set(EngineState.RESTARTING if again else EngineState.INITIALIZING)
            self._configure = False
            settings = self.settings
        try:
            engine = self._factory(settings)
            start = perf_counter()
            engine.start()
        except (NotInstalled, EngineFailure) as exc:
            missing = isinstance(exc, NotInstalled)
            state = EngineState.NOT_INSTALLED if missing else EngineState.ERROR
            with self._ready:
                self._broken = True
                self._note(str(exc), True)
                self._set(state, str(exc), result=None)
            return False
        self._engine, self._broken = engine, False
        with self._ready:
            spent = 1000 * (perf_counter() - start)
            identity = engine.identity
            self._note(f"{identity.name} answered uciok after {spent:.0f} ms")
            restarts = self._status.restarts + again
            self._set(
                EngineState.READY, identity=identity, settings=engine.settings,
                restarts=restarts,
            )  # fmt: skip
        return True

    def _apply(self) -> None:
        self._engine.configure(self.settings)
        with self._ready:
            used = self._engine.settings
            self._note(f"Settings: {used.threads} threads, {used.hash_mb} MiB hash")
            self._change(settings=used)
            # The stopped search runs again with the new settings.
            self._pending = self._pending or self._wanted
            if self._pending is None and self._status.state is EngineState.ANALYZING:
                self._set(EngineState.READY)

    def _recover(self, request: AnalysisRequest | None, reason: str) -> None:
        """Restart after a crash, but not without end."""
        now = perf_counter()
        while self._starts and now - self._starts[0] > MINUTE:
            self._starts.popleft()
        with self._ready:
            if self._closed:
                return
            self._note(reason, True)
            allowed = len(self._starts) < self.settings.max_restarts
            if not allowed:
                self._broken = True
                self._set(EngineState.ERROR, f"{reason}. Press 9 to restart.")
                return
            self._starts.append(now)
            self._active = self._stopped_at = self._deadline = None
        if self._start(again=True):
            with self._ready:
                self._pending = self._pending or self._wanted
                if self._pending is not None:
                    self._set(EngineState.ANALYZING)

    def _publish(self, result: AnalysisResult, state=EngineState.ANALYZING) -> bool:
        """The only way to the window. Late answers end here."""
        with self._ready:
            if self._wanted is not result.request:
                self._change(stale=self._status.stale + 1)
                return False
            self._set(state, result=result)
            return True

    def _analyze(self, request: AnalysisRequest) -> None:
        board, begin = request.position.board(), perf_counter()
        engine, name = self._engine, self._status.identity.name
        base = AnalysisResult(request, engine=name, claims=claims(board))
        if over := ending(board):
            self._publish(replace(base, ending=over, final=True), EngineState.COMPLETED)
            return
        key = cache_key(request, name, engine.settings)
        if (found := self.cache.get(key, request)) is not None:
            self._publish(found, EngineState.COMPLETED)
            return

        def wanted() -> bool:
            return self._wanted is request and not (self._configure or self._restart)

        with self._ready:
            limit = request.limits.seconds + self.settings.stop_s + 3
            self._deadline = perf_counter() + limit
            self._change(searches=self._status.searches + 1)
            if self._wanted is request:
                self._set(EngineState.ANALYZING)
        collector = Collector(min(request.limits.multipv, board.legal_moves.count()))
        first, shown = None, 0.0

        def result(final: bool) -> AnalysisResult:
            totals = collector.totals
            return replace(
                base,
                lines=collector.lines(board, final),
                nodes=totals.get("nodes", 0),
                nps=totals.get("nps", 0),
                time_ms=1000 * totals.get("time", 0.0),
                hashfull=totals.get("hashfull", 0),
                final=final,
                first_ms=first,
            )

        for info in engine.search(board, request.limits, wanted):
            if not wanted() or not collector.add(info):
                continue
            now = perf_counter()
            if first is None:
                first = 1000 * (now - begin)
            elif now - shown < PUBLISH:
                continue
            shown = now
            self._publish(result(False))
        with self._ready:
            asked = self._stopped_at
            if asked is not None or not wanted():
                spent = None if asked is None else 1000 * (perf_counter() - asked)
                self._change(cancelled=self._status.cancelled + 1, cancel_ms=spent)
                return
        done = result(True)
        if not done.lines:
            raise EngineFailure("The engine sent no usable line")
        self.cache.put(key, done)
        self._publish(done, EngineState.COMPLETED)
