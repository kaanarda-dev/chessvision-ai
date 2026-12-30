"""Phase 11 without Stockfish: rules, scores, lines, cache, service, process."""

import json
import sys
import threading
import zipfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter, sleep

import chess
import chess.engine
import pytest

from chessvision.engine import installation
from chessvision.engine.analysis_cache import AnalysisCache, cache_key
from chessvision.engine.analysis_result import AnalysisRequest, AnalysisResult
from chessvision.engine.analysis_service import AnalysisService
from chessvision.engine.engine_config import (
    CUSTOM,
    PRESETS,
    EngineSettings,
    SearchLimits,
    load_settings,
)
from chessvision.engine.engine_events import EngineState
from chessvision.engine.engine_health import HealthMonitor
from chessvision.engine.evaluation import Score, from_engine
from chessvision.engine.position import (
    AnalysisPosition,
    NoPosition,
    claims,
    ending,
    from_fen,
    from_game,
    from_pgn,
)
from chessvision.engine.principal_variation import Collector, convert
from chessvision.engine.stockfish_engine import EngineFailure, UciEngine
from chessvision.live.models import State
from chessvision.tracking.scenarios import boards, scenarios, seen
from chessvision.tracking.tracker import Tracker

FAKE = str(Path(__file__).with_name("fake_uci.py"))
START = AnalysisPosition(chess.STARTING_FEN)
FAST = EngineSettings(threads=2, hash_mb=32, startup_s=10, stop_s=1)
S = EngineState


def fake(mode="normal", note=None):
    command = [sys.executable, FAKE, mode, *([str(note)] if note else [])]
    return lambda settings: UciEngine(command, settings, "test")


@pytest.fixture
def make():
    made = []

    def build(mode="normal", note=None, settings=FAST):
        made.append(AnalysisService(settings, fake(mode, note)))
        return made[-1]

    yield build
    for service in made:
        service.close()


def limits(**values):
    return SearchLimits(CUSTOM, **(dict(depth=5, time_ms=None) | values))


def after(line: str) -> AnalysisPosition:
    board, moves = chess.Board(), []
    for san in line.split():
        moves.append(board.push_san(san).uci())
    return AnalysisPosition(chess.STARTING_FEN, tuple(moves))


# Settings


def test_presets_and_settings(tmp_path):
    settings = EngineSettings()
    assert settings.limits().time_ms == 1000 and settings.limits("QUICK").multipv == 3
    assert settings.limits("DEPTH 25").depth == 25
    assert settings.limits("DEPTH 25").seconds == 60  # Never without an end.
    assert limits(nodes=5000, time_ms=2000).describe() == "depth 5, 2 s, 5,000 nodes"
    assert all(settings.limits(p).describe() for p in PRESETS)
    fitted = replace(settings, threads=900, hash_mb=4096, multipv=5).fitting(
        dict(Threads=(1, 1024), Hash=(1, 512), MultiPV=(1, 2))
    )
    assert fitted.threads < 900 and (fitted.hash_mb, fitted.multipv) == (512, 2)
    for bad in (
        dict(threads=0), dict(threads=True), dict(preset="FAST"), dict(enabled=1),
        dict(path=" "), dict(custom=dict(speed=1)), dict(multipv=6),
        dict(custom=dict(depth=None)), dict(custom=dict(depth=99)),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            EngineSettings(**bad)
    path = tmp_path / "config.yaml"
    assert load_settings(path) == settings
    path.write_text("engine: {threads: 2, preset: DEEP}")
    assert load_settings(path).limits().time_ms == 5000
    for text in (
        "engine: {speed: 1}",
        "engine: 3",
        "engine: [",
        "engine: {threads: x}",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            load_settings(path)
    assert load_settings(Path("config.yaml")).threads >= 1  # The shipped file.


# Positions


@pytest.mark.parametrize(
    "fen, text, winner",
    [
        ("6k1/5ppp/8/8/8/8/1r3PPP/r5K1 w - - 0 1", "Checkmate, black", -1),
        ("R5k1/5ppp/8/8/8/8/8/K7 b - - 0 1", "Checkmate, white", 1),
        ("7k/5Q2/8/8/8/8/8/K7 b - - 0 1", "Stalemate", 0),
        ("7k/8/8/8/8/8/8/KB6 w - - 0 1", "insufficient", 0),
        ("7k/6r1/8/8/8/8/8/K1R5 b - - 150 99", "75 moves", 0),
    ],
)
def test_finished_games(make, fen, text, winner):
    found = ending(chess.Board(fen))
    assert text in found.text and found.winner == winner
    service = make()
    service.request(from_fen(fen), limits())
    result = service.wait(S.COMPLETED).result
    assert result.ending == found and result.score == Score("end", winner)
    assert result.final and not result.lines and service.status.searches == 0
    assert "Result:" in result.report()


def test_claims_are_not_endings():
    knights = "Nf3 Nf6 Ng1 Ng8 "
    third = after(knights * 2).board()
    assert ending(third) is None and claims(third) == ("threefold repetition",)
    assert claims(after(knights + "Nf3 Nf6 Ng1").board()) == (
        "a draw with a suitable next move",
    )
    assert "fivefold" in ending(after(knights * 4).board()).text
    fifty = chess.Board("7k/6r1/8/8/8/8/8/K1R5 b - - 100 90")
    assert ending(fifty) is None and claims(fifty)[0].startswith("50 moves")
    assert claims(chess.Board()) == ()


def test_the_key_knows_the_past():
    twice = after("Nf3 Nf6 Ng1 Ng8")
    assert twice.board().board_fen() == START.board().board_fen()
    assert twice.key != from_fen(twice.fen).key  # The past is missing in the FEN.
    assert twice.past_known and not from_fen(twice.fen).past_known
    # After a pawn move the earlier way no longer matters.
    assert (
        after("Nf3 e5 Ng1 e4").key == AnalysisPosition(after("Nf3 e5 Ng1 e4").fen).key
    )
    rights = "r3k2r/8/8/8/8/8/8/R3K2R w {} - 0 1"
    assert from_fen(rights.format("KQkq")).key != from_fen(rights.format("KQ")).key
    passing = "4k3/8/8/3pP3/8/8/8/4K3 w - {} 0 1"
    assert from_fen(passing.format("d6")).key != from_fen(passing.format("-")).key
    board = START.board()
    board.push_san("e4")
    assert START.board().move_stack == []  # Callers only ever get copies.
    with pytest.raises(ValueError):
        AnalysisPosition(chess.STARTING_FEN, ("e2e5",)).board()


def test_text_input():
    for bad in (
        "nonsense",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - ? 0 1 2",
    ):
        with pytest.raises(ValueError):
            from_fen(bad)
    middle = "r3k2r/pppq1ppp/2n5/3pP3/8/2N5/PPPQ1PPP/R3K2R"
    with pytest.raises(ValueError, match="Missing: castling"):
        from_fen(f"{middle} w ? - 0 1")
    found, number = from_pgn('1. e4 e5 2. Nf3 (2. f4) *\n\n[White "x"]\n\n1. d4 *')
    assert number == 2 and found.moves == ("e2e4", "e7e5", "g1f3")


def test_positions_of_the_tracked_game():
    tracker = Tracker()
    with pytest.raises(NoPosition, match="no game"):
        from_game(tracker.snapshot())
    tracker.set_fen(chess.STARTING_FEN)  # Capture is off: an imported game is fine.
    assert from_game(tracker.snapshot()).fen == chess.STARTING_FEN
    line = boards("e4 e5 Nf3 Nc6")
    for o in seen(line):
        tracker.look(State.STABLE, o.time)
        tracker.observe(o)
    snap = tracker.snapshot()
    found = from_game(snap)
    assert found.moves == ("e2e4", "e7e5", "g1f3", "b8c6") and "Nc6" in found.label
    assert from_game(snap, 0).moves == ("e2e4",)
    assert from_game(snap, -1).moves == ()
    for visual in (State.UNSTABLE, State.LOST, State.SEARCHING, State.ANALYZING):
        tracker.look(visual, tracker.now)
        with pytest.raises(NoPosition):
            from_game(tracker.snapshot())
        assert from_game(tracker.snapshot(), 1).moves == ("e2e4", "e7e5")


def test_uncertain_games_are_refused():
    fen, readings = scenarios()["several explanations"]
    tracker = Tracker()
    tracker.set_fen(fen)
    tracker.look(State.STABLE, 0)
    for o in readings:
        tracker.observe(o)
    with pytest.raises(NoPosition, match="Several"):
        from_game(tracker.snapshot())
    # No explanation: refused while capturing and also after the pause.
    tracker = Tracker()
    tracker.set_fen(chess.STARTING_FEN)
    tracker.look(State.STABLE, 0)
    (o,) = seen([chess.Board("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1")])
    tracker.observe(o)
    tracker.tick(o.time + 5)
    for visual in (State.STABLE, State.PAUSED):
        tracker.look(visual, tracker.now)
        with pytest.raises(NoPosition, match="does not fit"):
            from_game(tracker.snapshot())
    # Started in the middle: whose turn it is and the rest are unknown.
    tracker.look(State.STABLE, tracker.now)
    tracker.resynchronize()
    with pytest.raises(NoPosition, match="not complete"):
        from_game(tracker.snapshot())
    tracker.supply(turn="w", halfmove="0", fullmove="1")
    assert from_game(tracker.snapshot()).fen.endswith("w - - 0 1")


# Scores and lines


@pytest.mark.parametrize(
    "score, side, text",
    [
        (chess.engine.Cp(125), chess.WHITE, "+1.25"),
        (chess.engine.Cp(240), chess.BLACK, "-2.40"),
        (chess.engine.Cp(-240), chess.BLACK, "+2.40"),
        (chess.engine.Cp(0), chess.BLACK, "0.00"),
        (chess.engine.Mate(3), chess.WHITE, "+M3"),
        (chess.engine.Mate(-3), chess.BLACK, "+M3"),
        (chess.engine.Mate(5), chess.BLACK, "-M5"),
        (chess.engine.Mate(-5), chess.WHITE, "-M5"),
        (chess.engine.Mate(0), chess.WHITE, "0-1"),
        (chess.engine.MateGiven, chess.WHITE, "1-0"),
    ],
)
def test_scores_are_seen_from_white(score, side, text):
    found = from_engine(chess.engine.PovScore(score, side))
    assert found.text() == text
    assert found.seen_by(chess.WHITE) == found
    assert found.seen_by(chess.BLACK).flipped() == found


def test_bar_and_words():
    values = [Score("cp", v).share for v in (-9000, -300, 0, 50, 300, 9000)]
    assert values == sorted(values) and values[2] == 0.5
    assert values[1] + values[4] == pytest.approx(1)
    assert 0.03 < values[0] and values[-1] < 0.97  # Room is left for a mate.
    assert Score("mate", 9).share == 1 and Score("mate", -1).share == 0
    assert Score("end", 0).share == 0.5
    assert Score("mate", 9).pawns is None and Score("cp", 125).pawns == 1.25
    words = [Score("cp", v).meaning() for v in (10, 60, 200, -500)]
    assert len(set(words)) == 4 and words[3] == "Black is clearly better"
    assert "forced mate in 5" in Score("mate", -5).meaning()
    assert Score("end", 1).meaning() == "White won"


@pytest.mark.parametrize(
    "fen, moves, san",
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1 e8c8", "O-O O-O-O"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", "a8=N"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 7", "e5d6 e8d7", "exd6 Kd7"),
    ],
)
def test_lines_become_readable(fen, moves, san):
    board = chess.Board(fen)
    uci, text, numbers, places, cut = convert(
        board, [chess.Move.from_uci(m) for m in moves.split()]
    )
    assert " ".join(text) == san and " ".join(uci) == moves and not cut
    assert numbers[0].endswith(".") and len(places) == len(uci)
    assert board.fen() == fen  # The position itself never moves.
    bad = [chess.Move.from_uci(m) for m in (uci[0], "a1a8")]
    assert convert(board, bad)[4] and convert(board, bad)[0] == uci[:1]


def info(rank, move, depth=1, **more):
    score = chess.engine.PovScore(chess.engine.Cp(10), chess.WHITE)
    return dict(
        multipv=rank, depth=depth, score=score, pv=[chess.Move.from_uci(move)], **more
    )


def test_mixed_rounds_are_held_back():
    board, c = chess.Board(), Collector(2)
    assert not c.add(info(1, "e2e4", nodes=5)) and c.lines(board) == ()
    assert c.add(info(2, "d2d4"))
    # d4 overtakes e4. Until the second line follows, d4 would appear twice.
    assert not c.add(info(1, "d2d4", 2))
    assert [x.move for x in c.lines(board)] == ["e2e4", "d2d4"]
    assert not c.add(info(2, "d2d4", 2, lowerbound=True)) and not c.add(dict(nodes=9))
    assert [x.move for x in c.lines(board, final=True)] == ["e2e4", "d2d4"]
    assert c.add(info(2, "e2e4", 2)) and c.totals["nodes"] == 9
    assert [x.move for x in c.lines(board, final=True)] == ["d2d4", "e2e4"]
    lonely = Collector(3)
    lonely.add(info(1, "e2e4"))
    assert len(lonely.lines(board, final=True)) == 1


# Cache


def request(position=START, **values):
    return AnalysisRequest(1, 1, position, limits(**values))


def test_cache_separates_everything_that_matters():
    base = cache_key(request(), "A 1", FAST)
    others = [
        cache_key(request(depth=6), "A 1", FAST),
        cache_key(request(time_ms=100), "A 1", FAST),
        cache_key(request(nodes=100), "A 1", FAST),
        cache_key(request(multipv=2), "A 1", FAST),
        cache_key(request(), "A 2", FAST),
        cache_key(request(), "A 1", replace(FAST, threads=1)),
        cache_key(request(), "A 1", replace(FAST, hash_mb=64)),
        cache_key(request(after("Nf3 Nf6 Ng1 Ng8")), "A 1", FAST),
    ]
    assert len({base, *others}) == 9
    named = AnalysisRequest(1, 1, START, replace(limits(), preset="DEPTH 10"))
    assert cache_key(named, "A 1", FAST) == base


def test_cache_is_bounded(make):
    service = make()
    service.request(START, limits())
    done = service.wait(S.COMPLETED).result
    cache = AnalysisCache(2)
    assert cache.hit_rate is None and cache.get(("a",), done.request) is None
    for name in "abc":
        cache.put((name,), done)
    assert len(cache) == 2 and cache.get(("a",), done.request) is None
    assert cache.get(("b",), done.request).cached
    cache.put(("d",), done)  # b was used last, so c leaves.
    assert cache.get(("c",), done.request) is None and cache.hit_rate == 0.25
    cache.put(("e",), replace(done, final=False))
    assert len(cache) == 2 and cache.clear() == 2 and cache.hits == 0
    AnalysisCache(0).put(("a",), done)


# Service with a real process, but not a real engine


def test_a_complete_analysis(make, tmp_path):
    note = tmp_path / "talk.txt"
    service = make(note=note)
    assert service.status.state is S.STOPPED
    position = after("e4 e5")
    first = service.request(position, limits(multipv=3))
    status = service.wait(S.COMPLETED)
    result = status.result
    assert result.request.id == first and result.final and not result.cached
    assert [c.move for c in result.lines] == ["a2a3", "a2a4", "b1a3"]
    assert [c.score.text() for c in result.lines] == ["+0.40", "+0.30", "+0.20"]
    assert result.best.words() == ["2. a3"] and result.best.wdl.text() == "10/80/10"
    assert result.depth == 5 and result.nodes == 5000 and result.first_ms > 0
    assert (result.best.source, result.best.target) == ("a2", "a3")
    assert "1. a3 (a2a3)  +0.40" in result.report() and result.report().isascii()
    identity = status.identity
    assert identity.name == "Fake 1.0" and identity.network == "fake.nnue"
    assert identity.options["Hash"] == "16   (1 to 512)"
    text = note.read_text()
    # The engine gets the start and every move, so it knows repetitions.
    assert "position startpos moves e2e4 e7e5" in text
    assert "setoption name Threads value 2" in text and "Hash value 32" in text
    # Same question again: from memory. A deeper one: a new search.
    service.request(position, limits(multipv=3))
    assert service.wait(S.COMPLETED).result.cached and service.status.searches == 1
    service.request(position, limits(multipv=3, depth=6))
    assert not service.wait(S.COMPLETED).result.cached
    assert service.status.searches == 2 and service.status.request.revision == 1
    assert service.clear_cache() == 2
    service.close()
    service.close()
    assert service.status.state is S.STOPPED


def test_black_to_move_and_few_moves(make):
    service = make()
    service.request(after("e4"), limits())
    assert service.wait(S.COMPLETED).result.score.text() == "-0.40"
    service.request(from_fen("7k/8/8/8/8/8/1r6/K7 w - - 0 1"), limits(multipv=5))
    assert len(service.wait(S.COMPLETED).result.lines) == 1
    service = make("mate")
    service.request(after("e4"), limits())
    lines = service.wait(S.COMPLETED).result.lines
    assert [c.score.text() for c in lines] == ["-M1", "-M2", "-M3"]


def test_doubtful_engine_output(make):
    # python-chess already refuses a message with an illegal move.
    for mode in ("illegal", "silent"):
        service = make(mode, settings=replace(FAST, max_restarts=1))
        service.request(START, limits())
        status = service.wait(S.ERROR)
        assert "no usable line" in status.message and status.result is None
    service = make("bounds")
    service.request(START, limits())
    result = service.wait(S.COMPLETED).result
    assert result.score.text() == "+0.40" and result.depth == 2
    assert result.remark() == "ended at depth 2 of 5"


def until(condition, seconds=15):
    end = perf_counter() + seconds
    while not condition():
        assert perf_counter() < end
        sleep(0.005)


def test_only_the_newest_position_is_shown(make):
    service = make("slow", settings=replace(FAST, cache_size=0))
    path = [AnalysisPosition(chess.STARTING_FEN, after("e4 e5 Nf3 Nc6 Bb5").moves[:n])
            for n in range(6)]  # fmt: skip
    seen_results, stop = [], threading.Event()

    def look():
        while not stop.is_set():
            status = service.status
            if status.result and status.request:
                seen_results.append(
                    status.result.request.position.key == status.request.position.key
                )

    watcher = threading.Thread(target=look)
    watcher.start()
    service.request(path[0], limits())
    until(lambda: service.status.result)
    start = perf_counter()
    for _ in range(5):  # Rapid steps back and forward.
        for position in (*path, *reversed(path)):
            last = service.request(position, limits())
    assert perf_counter() - start < 1  # request() never waits for the engine.
    until(lambda: (r := service.status.result) and r.request.id == last)
    stop.set()
    watcher.join()
    assert seen_results and all(seen_results)
    # 61 requests, but skipped positions were never sent to the engine.
    assert service.status.searches < 61 and service._pending is None
    service.cancel(S.CANCELLED, keep=True)
    assert service.status.state is S.CANCELLED and service.status.result
    until(lambda: service.status.cancel_ms is not None)
    until(lambda: service._active is None)
    assert service.status.cancel_ms < 1000
    service.cancel(S.WAITING_FOR_POSITION, "why")
    assert service.status.result is None and service.status.message == "why"


def test_requests_from_many_threads(make):
    service = make()

    def ask(name):
        for i in range(20):
            service.request(after(name), limits(depth=1 + i % 5))

    threads = [threading.Thread(target=ask, args=(n,)) for n in ("e4", "d4", "c4")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    until(lambda: (r := service.status.result) and r.request.id == 60 and r.final)
    assert service.status.result.request is service.status.request


def test_new_settings_repeat_the_search(make, tmp_path):
    note = tmp_path / "talk.txt"
    service = make("slow", note)
    service.request(START, limits())
    until(lambda: service.status.result)
    service.configure(replace(FAST, threads=3, hash_mb=64))
    until(lambda: note.read_text().count("go ") == 2)
    assert service.status.settings.threads == 3
    assert "Threads value 3" in note.read_text()


def test_crash_is_repaired_once(make, tmp_path):
    service = make("once", tmp_path / "talk.txt")
    service.request(START, limits())
    status = service.wait(S.COMPLETED)
    assert status.restarts == 1 and status.result.lines
    assert any(e.failed for e in status.events)
    # The process ends between two searches.
    service._engine.kill()
    service.request(after("e4"), limits())
    until(lambda: (r := service.status.result) and r.final and r.lines)
    assert service.wait(S.COMPLETED).restarts == 2


def test_endless_crashes_stop(make):
    service = make("crash", settings=replace(FAST, max_restarts=2))
    service.request(START, limits())
    status = service.wait(S.ERROR)
    assert status.restarts == 2 and "Press 9" in status.message
    service.request(after("e4"), limits())  # Nothing is tried until a restart.
    assert service.status.state is S.ERROR
    service.cancel()
    assert service.status.state is S.ERROR
    service._factory = fake()
    service.request(after("e4"), limits())
    service.restart()
    assert service.wait(S.COMPLETED).result.lines


def test_an_engine_that_ignores_stop(make):
    service = make("deaf")
    service.request(START, limits())
    until(lambda: service.status.result)
    service._factory = fake()
    service.request(after("e4"), limits())
    until(lambda: (r := service.status.result) and r.final)
    assert service.status.restarts == 1
    assert any("does not answer" in e.text for e in service.status.events)


def test_a_search_without_end_is_closed(make):
    service = make("deaf")
    service.request(START, replace(limits(), cap_ms=100))
    until(lambda: service.status.result)
    service._factory = fake()
    assert service.wait(S.COMPLETED).restarts == 1


def test_close_does_not_wait_for_ever(make):
    service = make("deaf")
    service.request(START, limits())
    until(lambda: service.status.result)
    start = perf_counter()
    service.close()
    assert perf_counter() - start < 10 and service.status.state is S.STOPPED


def test_broken_programs(make, tmp_path):
    service = make("mute", settings=replace(FAST, startup_s=1))
    service.open()
    message = service.wait(S.ERROR).message
    assert "did not start" in message and str(Path.home()) not in message
    file = tmp_path / "engine.exe"
    file.write_text("no program")
    with pytest.raises(EngineFailure):
        UciEngine(str(file), FAST).start()
    service = AnalysisService(replace(FAST, path=str(tmp_path / "missing.exe")))
    service.request(START, limits())
    status = service.wait(S.NOT_INSTALLED)
    assert "engine.path" in status.message and status.result is None
    service.cancel()
    assert service.status.state is S.NOT_INSTALLED
    service.close()
    never = AnalysisService(FAST, fake())
    never.close()
    with pytest.raises(TimeoutError):
        never.wait(S.READY, seconds=0.01)


def test_a_defect_does_not_end_the_worker(make, monkeypatch):
    service = make()
    service.open()
    service.wait(S.READY)
    from chessvision.engine import analysis_service

    real, calls = analysis_service.claims, []

    def broken(board):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("defect")
        return real(board)

    monkeypatch.setattr(analysis_service, "claims", broken)
    service.request(START, limits())
    assert service.wait(S.COMPLETED).result.final and len(calls) == 2


def test_health(make):
    monitor = HealthMonitor()
    assert not monitor.sample(None).alive and not monitor.sample(2**30).alive
    service = make()
    service.open()
    service.wait(S.READY)
    until(lambda: service.status.health.alive)
    assert service.status.health.memory_mib > 1 and service.status.pid
    assert not UciEngine("x", FAST).pid


# Installation


def archive(tmp_path, content=b"program"):
    path = tmp_path / "engine.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name in installation.MEMBERS:
            z.writestr(f"stockfish/{name}", content)
        z.writestr("stockfish/../../evil.txt", "never unpacked")
    return path


def test_installation(tmp_path, monkeypatch):
    root = tmp_path / "engines"
    monkeypatch.setattr(installation.shutil, "which", lambda name: None)
    with pytest.raises(installation.NotInstalled, match="--install"):
        installation.find(root=root)
    path = archive(tmp_path)
    with pytest.raises(ValueError, match="wrong SHA-256"):
        installation.install(root, path)
    assert not root.exists()  # Nothing is unpacked before the check.
    monkeypatch.setattr(installation, "SHA256", installation.digest(path))
    found = installation.install(root, path)
    assert found.path.read_bytes() == b"program" and found.release == "sf_19"
    assert found.sha256 == installation.digest(found.path)
    assert not list(tmp_path.rglob("evil.txt"))
    assert installation.install(root, tmp_path / "unused") == found
    # A download takes the same way.
    found.path.unlink()

    def open_url(request, timeout):
        assert request.full_url.startswith("https://github.com/official-stockfish/")
        return path.open("rb")

    monkeypatch.setattr(installation.urllib.request, "urlopen", open_url)
    assert installation.install(root) == found
    (root / "broken").mkdir()
    (root / "broken" / "install.json").write_text("{")
    assert installation.find(root=root) == found
    assert installation.find(str(path)).release == "configured"
    monkeypatch.setattr(installation.shutil, "which", lambda name: str(path))
    assert installation.find(root=tmp_path / "x").release == "search path"
    assert json.loads((root / "sf_19" / "install.json").read_text())["source"]


def test_unfinished_result_text():
    result = AnalysisResult(request(), claims=("threefold repetition",))
    assert "NOT FINISHED" in result.report() and "May be claimed" in result.report()
    assert result.score is None and result.depth == 0 and result.remark() == ""
