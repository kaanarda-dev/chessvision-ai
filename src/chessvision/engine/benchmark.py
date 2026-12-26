"""Measure the installed engine on this computer. Drawn boards, no capture.

The parts use the same processor, so they must not run at the same time.
"""

import os
import platform
import statistics
from dataclasses import replace
from time import perf_counter, sleep

import chess
import psutil

from .analysis_service import AnalysisService, installed_engine
from .engine_config import CUSTOM, EngineSettings, SearchLimits
from .engine_events import EngineState
from .position import from_fen
from .principal_variation import Collector

KINDS = ("threads", "hash", "latency", "live")
POSITIONS = {
    "opening": "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "middlegame": "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N1P/PP1P1PP1/RNBQR1K1 b - - 0 9",  # noqa: E501
    "tactical": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "endgame": "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "forced mate": "r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1",
    "simplified": "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
}
THREADS, HASHES = (1, 2, 4, 6), (64, 128, 256, 512)


def middle(values, digits=1) -> dict:
    values = list(values)
    return dict(
        median=round(statistics.median(values), digits),
        low=round(min(values), digits),
        high=round(max(values), digits),
        count=len(values),
    )


def search(engine, fen: str, limits: SearchLimits) -> dict:
    """One search. A new start or a new table size empties the hash table."""
    board, process = chess.Board(fen), psutil.Process(engine.pid)
    c = Collector(min(limits.multipv, board.legal_moves.count()))
    used, begin, first = sum(process.cpu_times()[:2]), perf_counter(), None
    for info in engine.search(board, limits, lambda: True):
        if c.add(info) and first is None:
            first = 1000 * (perf_counter() - begin)
    wall = perf_counter() - begin
    lines = c.lines(board, final=True)
    return dict(
        depth=min(x.depth for x in lines),
        first_ms=first,
        wall_ms=1000 * wall,
        nodes=c.totals["nodes"],
        nps=c.totals["nps"],
        hashfull=c.totals.get("hashfull", 0) / 10,
        cpu_cores=(sum(process.cpu_times()[:2]) - used) / wall,
        memory_mib=process.memory_info().rss / 2**20,
        score=lines[0].score.text(),
        best=lines[0].move,
    )


def _sweep(settings, choices, limits, names, rounds) -> dict:
    """Interleaved, so that a warming processor touches every choice alike."""
    engine, runs = installed_engine(settings), {name: [] for name in choices}
    engine.start()
    try:
        for fen in POSITIONS.values():  # Warm up, not counted.
            search(engine, fen, replace(limits, time_ms=100))
        for turn in range(rounds):
            order = list(choices)
            order = order[turn % len(order) :] + order[: turn % len(order)]
            for choice in order:
                engine.configure(choices[choice])
                for name in names:
                    row = search(engine, POSITIONS[name], limits)
                    runs[choice].append(dict(position=name, **row))
    finally:
        engine.close()
    out = {}
    for choice, rows in runs.items():
        out[str(choice)] = dict(
            nps=middle((r["nps"] for r in rows), 0),
            cpu_cores=middle((r["cpu_cores"] for r in rows), 2),
            memory_mib=middle((r["memory_mib"] for r in rows), 0),
            first_ms=middle(r["first_ms"] for r in rows),
            wall_ms=middle(r["wall_ms"] for r in rows),
            hashfull_percent=middle(r["hashfull"] for r in rows),
            depth={
                n: middle((r["depth"] for r in rows if r["position"] == n), 0)
                for n in names
            },
        )
    return dict(limits=limits.describe(), rounds=rounds, summary=out, runs=runs)


def threads(settings: EngineSettings, rounds=3) -> dict:
    choices = {n: replace(settings, threads=n) for n in THREADS}
    limits = SearchLimits(CUSTOM, time_ms=1000, multipv=settings.multipv)
    return _sweep(settings, choices, limits, list(POSITIONS), rounds)


def hashes(settings: EngineSettings, rounds=3) -> dict:
    """Five seconds, because a short search cannot fill a large table."""
    choices = {n: replace(settings, hash_mb=n) for n in HASHES}
    limits = SearchLimits(CUSTOM, time_ms=5000, multipv=settings.multipv)
    return _sweep(settings, choices, limits, ["middlegame"], rounds)


def latency(settings: EngineSettings, starts=5, stops=40) -> dict:
    """Start of the process, change of position, stop, and time per depth."""
    opened = []
    for _ in range(starts):
        service, begin = AnalysisService(settings), perf_counter()
        service.open()
        service.wait(EngineState.READY)
        opened.append(1000 * (perf_counter() - begin))
        service.close()
    service, cancelled, first, asked = AnalysisService(settings), [], [], []
    deep = SearchLimits(CUSTOM, time_ms=60_000, multipv=settings.multipv)
    places = [from_fen(f) for n, f in POSITIONS.items() if n != "simplified"]
    out = {}
    try:
        service.open()
        service.wait(EngineState.READY)
        for i in range(stops):
            begin = perf_counter()
            wanted = service.request(places[i % len(places)], deep)
            asked.append(1000 * (perf_counter() - begin))
            while (r := service.status.result) is None or r.request.id != wanted:
                sleep(0.0005)
            first.append(1000 * (perf_counter() - begin))
            sleep(0.1)
            count = service.status.cancelled
            if i % 2:
                service.cancel()
                while service.status.cancelled == count:
                    sleep(0.0005)
                cancelled.append(service.status.cancel_ms)
        service.cancel()
        for depth in (10, 15, 20):
            spent = {}
            for name, fen in POSITIONS.items():
                service.request(from_fen(fen), settings.limits(f"DEPTH {depth}"))
                done = service.wait(EngineState.COMPLETED, seconds=70).result
                spent[name] = round(done.time_ms)
            out[f"depth {depth} ms"] = spent
    finally:
        service.close()
    return dict(
        startup_ms=middle(opened),
        request_call_ms=middle(asked, 3),
        change_to_first_lines_ms=middle(first),
        cancel_ms=middle(cancelled),
        **out,
    )


def live(settings: EngineSettings, seconds=6, rounds=2) -> dict:
    """The live window on a moving drawn game while the engine works."""
    from chessvision.detection.models import DetectionConfig
    from chessvision.live.evaluation import window
    from chessvision.live.inference_engine import load_engine
    from chessvision.live.models import load_settings
    from chessvision.live.scenes import Painter
    from chessvision.specialist.store import Store
    from chessvision.tracking.evaluation import game_pictures
    from chessvision.tracking.panel import TrackingPanel
    from chessvision.tracking.service import TrackingService

    wanted, painter = load_settings(), Painter.from_theme(Store())
    images, runs = game_pictures(painter), {}
    cases = ["tracking page", "engine idle", *(f"{n} threads" for n in THREADS)]
    for turn in range(rounds):
        for case in cases if turn % 2 == 0 else reversed(cases):
            count = int(case.split()[0]) if case[0].isdigit() else settings.threads
            service = AnalysisService(replace(settings, threads=count))
            panel = TrackingPanel(TrackingService(), engine=service)
            panel.service.submit(lambda t: t.set_fen(chess.STARTING_FEN))
            panel.show(1 if case == "tracking page" else 5)
            if case[0].isdigit():
                service.wait(EngineState.READY)
                ui = panel.engine.ui
                # One endless search, the worst case for the rest.
                ui.imported, ui.use_import = from_fen(POSITIONS["middlegame"]), True
                ui.limits = SearchLimits(CUSTOM, time_ms=600_000, cap_ms=600_000)
                ui.running = True
            psutil.cpu_percent()
            found = window(
                load_engine, (wanted.backend, wanted.device), painter, wanted,
                DetectionConfig(), seconds, images, panel,
            )  # fmt: skip
            stats, status = panel.service.stats.snapshot(), service.status
            runs.setdefault(case, []).append(
                dict(
                    recognition_fps=found["fps"]["recognition"],
                    display_fps=found["fps"]["display"],
                    display_ms=found["median_ms"].get("display"),
                    end_to_end_ms=found["median_ms"].get("active_end_to_end"),
                    model_ms=found["median_ms"].get("inference"),
                    move_check_ms=round(stats["median_ms"].get("validation", 0), 2),
                    tracking_delay_ms=round(
                        stats["median_ms"].get("queue to result", 0), 2
                    ),
                    moves_found=panel.service.snapshot.counts.get("move", 0),
                    computer_cpu_percent=psutil.cpu_percent(),
                    engine_nps=status.result.nps if status.result else None,
                    engine_cores=round(status.health.cpu_cores, 1),
                    engine_mib=round(status.health.memory_mib),
                )
            )
            panel.service.close()
            service.close()
    return dict(seconds=seconds, runs=runs)


def run(kind: str, settings: EngineSettings) -> dict:
    parts = dict(threads=threads, hash=hashes, latency=latency, live=live)
    return dict(
        kind=kind,
        computer=dict(
            processor=platform.processor(),
            logical_processors=os.cpu_count(),
            memory_gib=round(psutil.virtual_memory().total / 2**30, 1),
        ),
        settings=dict(threads=settings.threads, hash_mb=settings.hash_mb),
        positions=POSITIONS,
        result=parts[kind](settings),
    )
