"""Phase 11 pages, keys and commands with a fake engine. No screen."""

import json
from time import perf_counter, sleep

import chess
import cv2
import numpy as np
import pytest
from live_fixture import make_engine
from test_engine import FAST, fake
from test_tracking_window import Idle, Tools, feed

from chessvision import cli as main_cli
from chessvision.engine import cli, view
from chessvision.engine import panel as engine_panel
from chessvision.engine.analysis_service import AnalysisService
from chessvision.engine.engine_config import EngineSettings
from chessvision.engine.engine_events import MEANING, EngineState
from chessvision.engine.installation import Installation, NotInstalled
from chessvision.live.app import LiveApp
from chessvision.live.controller import Controller
from chessvision.live.models import LiveSettings, State
from chessvision.tracking.panel import TrackingPanel
from chessvision.tracking.scenarios import boards
from chessvision.tracking.service import TrackingService

S = EngineState


class Answers(Tools):
    value = None

    def number(self, *args):
        return self.value


def build(tmp_path, mode="normal", service=None):
    service = service or AnalysisService(FAST, fake(mode))
    return TrackingPanel(TrackingService(), tmp_path / "s", Answers(), service)


@pytest.fixture
def panel(tmp_path):
    panel = build(tmp_path)
    yield panel
    panel.close()


def draw(panel, side="white"):
    return panel.compose(Idle(), side, "", "", (0, 0, 0), False)


def finished(panel, seconds=15):
    """Draw until the lines of the shown position are complete."""
    end = perf_counter() + seconds
    engine = panel.engine
    while True:
        draw(panel)
        scene = engine.scene(panel.service.snapshot, panel.ui.review, "white")
        if scene.result and scene.result.final:
            return scene
        assert perf_counter() < end
        sleep(0.01)


def press(panel, *actions):
    draw(panel)
    for action in actions:
        box = next(b for b, a in panel.hits if a == action)
        text = panel.click(box[0] + 2, box[1] + 2)
        draw(panel)
    return text


def test_nothing_runs_by_itself(panel):
    assert panel.engine.service.status.state is S.STOPPED
    feed(panel.service, chess.Board())
    panel.key("w")
    panel.service.flush()
    draw(panel)
    assert panel.engine.service.status.state is S.STOPPED  # Page 2 needs no engine.
    panel.key("6")
    panel.engine.service.wait(S.READY)
    for _ in range(3):
        draw(panel)
    assert panel.engine.service.status.searches == 0 and not panel.engine.ui.running
    # The tracked game needs a second press, once.
    assert "never for a game in progress" in panel.key("g")[1].replace("  ", " ")
    assert not panel.engine.ui.running
    panel.key("g")
    assert finished(panel).position.fen == chess.STARTING_FEN


def test_lines_follow_the_game(panel):
    line = boards("e4 e5 Nf3")
    feed(panel.service, line[0])
    panel.key("w")
    panel.key("6")
    panel.key("g")
    panel.key("g")
    finished(panel)
    for board in line[1:]:
        feed(panel.service, board)
        scene = finished(panel)
        assert scene.position.fen == board.fen(en_passant="legal")
        assert scene.result.request.position.key == scene.position.key
    before = panel.service.snapshot
    # Earlier moves, from the shared look back of page 2.
    panel.key(",")
    assert finished(panel).position.moves == ("e2e4", "e7e5")
    panel.wheel(True)
    # A board that moves or disappears has no analysis.
    panel.service.feed(state_of(State.UNSTABLE))
    end = perf_counter() + 5
    while panel.engine.service.status.state is not S.WAITING_FOR_POSITION:
        assert perf_counter() < end
        draw(panel)
        sleep(0.01)
    scene = panel.engine.scene(panel.service.snapshot, None, "white")
    assert scene.result is None and "not stable" in scene.reason
    draw(panel)
    feed(panel.service, line[-1])
    finished(panel)
    assert panel.service.snapshot.node == before.node  # The game never changed.
    # Another page stops the engine, coming back continues.
    panel.key("1")
    assert panel.engine.service.status.state is S.PAUSED
    panel.key("7")
    finished(panel)


def state_of(visual):
    from chessvision.live.board_state import BoardState

    return BoardState(visual, frame_id=10_000, epoch=0, orientation="white")


def test_import_and_walk(panel, tmp_path):
    panel.key("6")
    tools, engine = panel.tools, panel.engine
    assert "Nothing is imported" in panel.key("b")[1]
    assert "Nothing was" in panel.key("i")[1]
    tools.answer = "8/8/8/8/8/8/8/8 w - - 0 1"
    assert "Not imported" in panel.key("i")[1]
    tools.answer = ""
    assert "Nothing was" in panel.key("i")[1]
    tools.path = tmp_path / "a.pgn"
    tools.path.write_text('1. e4 e5 2. Nf3 *\n\n[White "b"]\n\n1. d4 *')
    assert "first of 2" in panel.key("i")[1]
    assert panel.service.snapshot.node is None  # Independent of tracking.
    panel.key("g")  # An imported game needs no second press.
    assert finished(panel).position.moves == ("e2e4", "e7e5", "g1f3")
    panel.key(",")
    panel.wheel(False)
    scene = finished(panel)
    assert scene.position.moves == ("e2e4",) and "move 1 of 3" in scene.position.label
    for _ in range(5):
        panel.key(".")
    assert engine.ui.cursor == 3
    panel.key("b")  # Back to the tracked game, which was never confirmed.
    assert not engine.ui.use_import and not engine.ui.running
    draw(panel)
    panel.key("b")
    assert engine.ui.use_import
    tools.path.write_bytes(b" " * 5_000_001)
    assert "too large" in panel.key("i")[1]


def test_line_selection_and_copy(panel):
    tools, engine = panel.tools, panel.engine
    panel.key("6")
    for key in "vxk":
        assert "no" in panel.key(key)[1]
    assert "no complete position" in panel.key("u")[1]
    assert "no analysis" in panel.key("c")[1]
    tools.answer = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 7"
    panel.key("i")
    panel.key("g")
    scene = finished(panel)
    best = scene.result.best
    panel.key("k")
    assert tools.copied == f"{best.san[0]} ({best.move})"
    panel.key("c")
    assert tools.copied == scene.result.report()
    panel.key("u")
    assert tools.copied == tools.answer
    tools.copy = lambda text: False
    assert "not available" in panel.key("k")[1]
    panel.key("v")
    assert engine.ui.line == 1
    press(panel, ("line", 2))
    assert engine.ui.line == 2
    panel.key("z")
    assert engine.ui.ply == 0
    panel.key("x")
    draw(panel, "black")
    after = engine.scene(panel.service.snapshot, None, "white")
    assert after.placement == scene.result.lines[2].boards[0] != scene.placement
    assert after.position.key == scene.position.key  # Only the picture moved.
    panel.key("x")
    assert engine.ui.ply == 1  # The line has one move.
    panel.key("z")
    assert engine.ui.frozen is None
    panel.key("x")
    tools.answer = chess.STARTING_FEN
    panel.key("i")
    finished(panel)
    assert engine.ui.ply == 0 and engine.ui.line == 0


def test_settings_by_key_and_click(panel):
    tools, engine = panel.tools, panel.engine
    panel.key("6")
    engine.service.wait(S.READY)
    assert engine.ui.limits.preset == "BALANCED"
    assert "DEEP" in panel.key("p")[1]
    assert "3 candidate" not in panel.key("l")[1] and engine.ui.limits.multipv == 4
    panel.key("l")
    assert "1 candidate" in panel.key("l")[1]
    panel.key("+")
    assert engine.ui.limits.preset == "CUSTOM" and engine.ui.limits.depth == 15
    assert engine.ui.limits.time_ms == 5000
    panel.key("-")
    assert engine.ui.limits.depth == 14
    assert "Nothing was changed" in press(panel, ("ask", "time_ms"))
    tools.value = 0
    press(panel, ("ask", "time_ms"))
    assert engine.ui.limits.time_ms is None
    assert "needs a depth" in press(panel, ("ask", "depth"))
    tools.value = 5000
    press(panel, ("ask", "nodes"), ("key", "h"))
    assert engine.ui.limits.nodes == 5000 and engine.ui.compact
    tools.value = 3
    press(panel, ("ask", "threads"))
    end = perf_counter() + 10
    while engine.service.status.settings.threads != 3:
        assert perf_counter() < end
        sleep(0.01)
    tools.answer = chess.STARTING_FEN
    panel.key("i")
    panel.key("g")
    finished(panel)
    assert "1 entries" in panel.key("8")[1]
    assert "restarted" in panel.key("9")[1]
    while engine.service.status.restarts != 1:
        assert perf_counter() < end + 10
        sleep(0.01)
    engine.service.wait(S.COMPLETED)  # The old lines stay until then.
    finished(panel)
    assert "stopped" in panel.key("g")[1]
    assert engine.service.status.state is S.PAUSED
    assert draw(panel) is not None and panel.key("q") == (False, None)


def test_stop_while_thinking(tmp_path):
    panel = build(tmp_path, "slow")
    try:
        panel.key("6")
        panel.tools.answer = chess.STARTING_FEN
        panel.key("i")
        panel.key("g")
        end = perf_counter() + 10
        while panel.engine.service.status.result is None:
            assert perf_counter() < end
            draw(panel)
            sleep(0.01)
        panel.key("g")
        assert panel.engine.service.status.state is S.CANCELLED
        scene = panel.engine.scene(panel.service.snapshot, None, "white")
        assert scene.result.lines and not scene.result.final
        draw(panel)
    finally:
        panel.close()


def test_every_page_without_an_engine(tmp_path, monkeypatch):
    def missing(settings):
        raise NotInstalled("Stockfish is not installed.")

    panel = build(tmp_path, service=AnalysisService(FAST, missing))
    try:
        for key in "6712345":
            panel.key(key)
            if panel.page:
                draw(panel)
        panel.key("6")
        panel.engine.service.wait(S.NOT_INSTALLED)
        panel.tools.answer = chess.STARTING_FEN
        panel.key("i")
        panel.key("g")
        draw(panel)
        # Everything of the earlier phases still works.
        feed(panel.service, *boards("e4")[:1])
        panel.key("w")
        feed(panel.service, *boards("e4")[1:])
        assert panel.service.snapshot.rows[0].san == "e4"
        panel.key("\t")
        assert panel.page == 6
        panel.key("\t")
        assert panel.page == 0
    finally:
        panel.close()
    assert set(MEANING) == set(EngineState)


def test_special_moves_and_results_are_drawn(panel):
    canvas = np.zeros((838, 1480, 3), np.uint8)
    area = view.EXPANDED.board
    for fen, uci in (
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 7", "e5d6"),
    ):
        board = chess.Board(fen)
        line = view.Candidate(
            1, view.Score("cp", 20), (uci,), ("x",), ("1.",), ("8",), 1, 1, 1, 1, 1.0
        )
        for side in ("white", "black"):
            canvas[:] = 0
            view.draw_candidate(canvas, area, board, line, (1, 2, 3), side)
            ys, xs = np.nonzero(canvas.any(2))
            x, y, size, _ = area
            assert xs.min() >= x and xs.max() < x + size
            assert ys.min() >= y and ys.max() < y + size
    panel.key("6")
    panel.engine.service.wait(S.READY)
    for fen in (
        "6k1/5ppp/8/8/8/8/1r3PPP/r5K1 w - - 0 1",
        "7k/6r1/8/8/8/8/8/K1R5 b - - 100 90",
    ):
        panel.tools.answer = fen
        panel.key("i")
        if not panel.engine.ui.running:
            panel.key("g")
        finished(panel)
        panel.key("h")
        draw(panel, "black")


def test_the_bar_belongs_to_white():
    def light(share, score, side):
        canvas = np.zeros((300, 60, 3), np.uint8)
        view.draw_bar(canvas, (10, 10, 24, 200), share, score, side)
        # Without the number at the ends and the line in the middle.
        rows = [*range(30, 100), *range(120, 190)]
        return canvas[rows, 12].mean(1) > 200

    winning = view.Score("cp", 300)
    low = light(winning.share, winning, "white")
    assert low[-1] and not low[0] and low.mean() > 0.6
    high = light(winning.share, winning, "black")
    assert high[0] and not high[-1]
    assert light(1.0, view.Score("mate", 2), "white").all()
    assert not light(0.0, view.Score("mate", -2), "white").any()
    empty = light(0.5, None, "white")  # No value does not look like equal.
    assert not empty.any()


def test_text_stays_inside():
    words = "12. Nf3 Nc6 13. Bb5 a6 14. Ba4 Nf6 15. O-O Be7".split()
    rows = view.flow(words, 0.42, 120, 2)
    assert len(rows) == 2 and rows[-1].endswith("..")
    assert all(view.width(r, 0.42) <= 120 for r in rows)
    assert " ".join(view.flow(words, 0.42, 5000, 2)) == " ".join(words)
    assert view.clip("", 0.4, 0) == "" and view.clip("x" * 99, 0.4, 50).endswith("..")
    assert [view.count(n) for n in (7, 1500, 2_600_000, 3 * 10**9)] == [
        "7", "1.5k", "2.6M", "3.0G",
    ]  # fmt: skip


def test_live_window_reaches_the_engine(tmp_path):
    panel = build(tmp_path)
    control = Controller(
        lambda *a: make_engine()[1], None, LiveSettings(), listener=panel.service.feed
    )
    app = LiveApp(control, tmp_path, True, tracking=panel)
    try:
        assert app.render() is not None
        assert "engine" in " ".join(t for _, t in engine_panel.HELP)
        app.key(ord("6"))
        assert panel.page == 5 and app.render().shape == (838, 1480, 3)
        app.key(ord("c"))  # Means copy here, not the scores of page 1.
        assert not app.options.scores
        box = next(b for b, a in panel.hits if a == ("key", "h"))
        app._mouse(cv2.EVENT_LBUTTONDOWN, box[0] + 1, box[1] + 1, 0, None)
        assert panel.engine.ui.compact
        app.key(ord("1"))
        app.key(ord("c"))
        assert app.options.scores and not control.running
    finally:
        control.close()
        panel.close()


# Commands


@pytest.fixture
def command(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "default_root", lambda: tmp_path / "datasets")
    monkeypatch.setattr(cli, "AnalysisService", lambda s: AnalysisService(s, fake()))
    note = tmp_path / "program"
    note.write_bytes(b"x")
    found = Installation(note, "test", cli.digest(note))
    monkeypatch.setattr(cli, "find", lambda path: found)
    monkeypatch.setattr(cli, "install", lambda archive: found)
    return tmp_path


def test_engine_commands(command, capsys, monkeypatch):
    def run(*args):
        code = main_cli.main(["engine", *args])
        return code, capsys.readouterr()

    assert "--benchmark" in run()[1].out
    code, text = run("--status")
    data = json.loads(text.out)
    assert code == 0 and data["name"] == "Fake 1.0" and data["program_unchanged"]
    assert str(command) not in text.out
    assert "is installed" in run("--install")[1].out
    code, text = run("--depth", "3", "--multipv", "2")
    assert code == 0 and text.out.count("depth 3/5") == 2
    code, text = run("--analyze", "--fen", "7k/8/8/8/8/8/1r6/K7 w - - 4 9", "--json")
    assert json.loads(text.out)["lines"][0]["uci"] == "a1b2"
    assert "repetitions" in run("--fen", "7k/8/8/8/8/8/1r6/K7 w - - 4 9")[1].out
    pgn = command / "a.pgn"
    pgn.write_text("1. f3 e5 2. g4 Qh4# 0-1")
    assert "black won" in run("--pgn", str(pgn))[1].out
    assert "Result" not in run("--pgn", str(pgn), "--ply", "3")[1].out
    for bad in (
        ("--fen", "x"), ("--ply", "2"), ("--pgn", str(pgn), "--ply", "9"),
        ("--depth", "99"), ("--depth", "3", "--preset", "quick"),
        ("--pgn", "missing.pgn"), ("--status", "--archive", "x"),
    ):  # fmt: skip
        code, text = run(*bad)
        assert code == 1 and text.err.startswith("ChessVision:")
    assert run("--preset", "deep")[0] == 0
    from chessvision.engine import benchmark
    from chessvision.live import cli as live_cli

    monkeypatch.setattr(benchmark, "run", lambda kind, settings: dict(kind=kind))
    assert run("--benchmark")[0] == 0
    assert len(list((command / "engines" / "reports").glob("threads_*.json"))) == 1
    opened = []
    monkeypatch.setattr(live_cli, "main", lambda argv: opened.append(argv) or 0)
    assert run("--inspect")[0] == 0 and opened[0][:2] == ["--page", "7"]


def test_failures_of_the_command(command, capsys, monkeypatch):
    broken = fake("mute")
    quick = EngineSettings(startup_s=1)
    monkeypatch.setattr(cli, "load_settings", lambda path: quick)
    monkeypatch.setattr(cli, "AnalysisService", lambda s: AnalysisService(s, broken))
    assert cli.main(["--status"]) == 1 and cli.main(["--depth", "2"]) == 1
    assert "did not start" in capsys.readouterr().err


def test_benchmark_parts(monkeypatch):
    """The measuring code itself. Its numbers here mean nothing."""
    from chessvision.engine import benchmark
    from chessvision.live import evaluation as live_evaluation
    from chessvision.live.scenes import Painter

    settings = EngineSettings(threads=1, hash_mb=16)
    monkeypatch.setattr(benchmark, "installed_engine", fake())
    found = benchmark.threads(settings, rounds=1)
    assert set(found["summary"]) == {"1", "2", "4", "6"}
    assert found["summary"]["2"]["nps"]["count"] == len(benchmark.POSITIONS)
    assert benchmark.hashes(settings, rounds=1)["summary"]["512"]["depth"]
    patient = fake("patient")
    monkeypatch.setattr(
        benchmark, "AnalysisService", lambda s: AnalysisService(s, patient)
    )
    found = benchmark.latency(settings, starts=1, stops=2)
    assert found["cancel_ms"]["count"] == 1 and found["change_to_first_lines_ms"]
    pages = []

    def window(load, choice, painter, live, detection, seconds, images, panel):
        pages.append(panel.page)
        draw(panel)
        return dict(fps=dict(recognition=1, display=1), median_ms={})

    monkeypatch.setattr(live_evaluation, "window", window)
    monkeypatch.setattr(Painter, "from_theme", lambda store: make_engine()[0])
    runs = benchmark.live(settings, rounds=1)["runs"]
    assert pages == [1, 5, 5, 5, 5, 5] and set(runs) >= {"engine idle", "6 threads"}
    monkeypatch.setattr(benchmark, "hashes", lambda s: 5)
    report = benchmark.run("hash", settings)
    assert report["result"] == 5 and report["computer"]["logical_processors"]
