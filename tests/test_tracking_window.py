"""Phase 10 threads, pages and commands. Project artwork, no screen."""

import json
from time import perf_counter, sleep

import chess
import cv2
import numpy as np
import pytest
from live_fixture import make_engine

from chessvision import cli as main_cli
from chessvision.detection.models import DetectionConfig
from chessvision.live import cli as live_cli
from chessvision.live.app import LiveApp
from chessvision.live.board_state import BoardState
from chessvision.live.controller import Controller
from chessvision.live.models import LiveSettings, State
from chessvision.live.replay import ReplaySource
from chessvision.live.scenes import Painter, Scene
from chessvision.tracking import cli, evaluation, inspector, session, view
from chessvision.tracking.board_converter import to_ids
from chessvision.tracking.panel import TrackingPanel
from chessvision.tracking.scenarios import boards, scenarios
from chessvision.tracking.service import TrackingService
from chessvision.tracking.settings import TrackingSettings
from chessvision.tracking.tracker import Sync, Tracker, Tracking

LINE = "e4 e5 Nf3 Nc6 Bb5 a6"
MIDDLE = "r3k2r/pppq1ppp/2n5/3pP3/8/2N5/PPPQ1PPP/R3K2R"


class Tools:
    """Answers of the user, no real dialogs and no clipboard."""

    def __init__(self):
        self.answer = self.path = self.copied = None

    def text(self, *args):
        return self.answer

    def file(self, *args):
        return self.path

    def copy(self, text):
        self.copied = text
        return True


@pytest.fixture(scope="module")
def world():
    return make_engine()


@pytest.fixture
def panel(tmp_path):
    panel = TrackingPanel(TrackingService(), tmp_path / "sessions", Tools())
    yield panel
    panel.service.close()


def state(placement, frame, side="white", visual=State.STABLE, epoch=0):
    ids = None if placement is None else np.array(to_ids(placement, side))
    # confirmed is last_stable while the state is STABLE.
    return BoardState(
        visual, frame_id=frame, epoch=epoch, orientation=side, last_stable=ids
    )


def feed(service, *positions, side="white"):
    for board in positions:
        place = board if isinstance(board, str) else board.board_fen()
        frame = service.tracker.last_id + 1
        service.feed(state(place, frame, side))
        service.flush()


def draw(panel, view_=None):
    return panel.compose(view_ or Idle(), "white", "", "", (0, 0, 0), False)


class Idle:
    """The live view before the first capture."""

    frame = engine = loading = notice = error = None
    running = False
    state = BoardState(State.PAUSED)


# Service


def test_service_follows_and_survives(panel):
    service = panel.service
    line = boards(LINE)
    feed(service, line[0])
    panel.key("w")
    feed(service, *line[1:4])
    assert [r.san for r in service.snapshot.rows] == ["e4", "e5", "Nf3"]
    before = len(service.tracker.decisions)
    service.feed(state(line[3].board_fen(), 90))  # The same board costs nothing.
    service.flush()
    assert len(service.tracker.decisions) == before
    service.feed(state(None, 91, visual=State.LOST))
    end = perf_counter() + 5
    while service.snapshot.state is not Tracking.BOARD_LOST:
        assert perf_counter() < end
        sleep(0.01)
    # Turning the board changes the picture, not the game.
    service.feed(state(line[3].board_fen(), 95, "black", epoch=1))
    service.flush()
    assert len(service.snapshot.rows) == 3 and service.snapshot.sync is Sync.SYNCED

    def explode(tracker):
        raise RuntimeError("defect")

    service.submit(explode)
    service.flush()
    assert service.notice[2] and "failed" in service.notice[1]
    feed(service, line[4])
    assert service.snapshot.node.record.san == "Nc6"
    assert service.stats.snapshot()["median_ms"]["validation"] < 1000


def test_queue_is_bounded():
    service = TrackingService(TrackingSettings(queue=2))
    try:
        gate = []

        def hold(tracker):
            while not gate:
                sleep(0.005)

        service.submit(hold)
        sleep(0.05)
        start = perf_counter()
        for i, board in enumerate(boards(LINE)):
            service.feed(state(board.board_fen(), i))
        assert perf_counter() - start < 1  # feed() never waits for the tracker.
        gate.append(1)
        service.flush()
        assert service.dropped == 5
        with pytest.raises(TimeoutError):
            gate.clear()
            service.submit(hold)
            service.flush(0.05)
        gate.append(1)
    finally:
        service.close()


# Panel


def test_panel_without_a_game(panel):
    for page in range(5):
        panel.show(page)
        if page:
            assert draw(panel).shape == (838, 1480, 3)
    assert "no position" in panel.key("u")[1]
    assert "nothing to choose" in panel.key("j")[1]
    assert "nothing to choose" in panel.key("\r")[1]
    assert panel.key("g") == (False, None)
    for key in ("w", "e", "y", "y"):
        panel.key(key)
        panel.service.flush()
        assert key == "y" or panel.service.notice[2]
    panel.key("\t")
    assert panel.page == 0
    panel.close()
    assert not panel.folder.exists()


def test_panel_commands(panel):
    service, tools = panel.service, panel.tools
    line = boards(LINE)
    feed(service, line[0])
    assert "Only the pieces" in panel.key("u")[1]
    panel.key("w")
    service.flush()
    assert panel.page == 1 and "standard start" in service.notice[1]
    feed(service, *line[1:])
    assert "again" in panel.key("w")[1]  # A running game is not replaced at once.
    panel.key("u")
    assert tools.copied == line[6].fen(en_passant="legal")
    # Looking back does not move the game.
    for key, wanted in ((",", 4), (",", 3), (".", 4), (".", None), (".", None)):
        panel.key(key)
        assert panel.ui.review == wanted
    panel.key(",")
    draw(panel)
    row = next(b for b, a in panel.hits if a == ("row", 1))
    panel.click(row[0] + 2, row[1] + 2)
    assert panel.ui.review == 1 and service.snapshot.node.record.san == "a6"
    start = next(b for b, a in panel.hits if a == ("row", -1))
    panel.click(start[0] + 2, start[1] + 2)
    draw(panel)
    panel.wheel(True)
    assert panel.ui.review == 0 and panel.click(1470, 830) is None
    panel.show(2)
    panel.wheel(False)
    assert panel.ui.decision == 6  # The one before the newest of eight.
    draw(panel)
    panel.wheel(True)
    assert panel.ui.decision is None
    # Save, reset, load.
    panel.key("a")
    panel.key("e")
    service.flush()
    assert len(list((panel.folder / "exports").glob("*.pgn"))) == 1
    panel.show(4)
    assert len(panel.ui.sessions) == 1
    assert "again" in panel.key("0")[1]
    panel.key("0")
    service.flush()
    assert service.snapshot.node is None and "saved" in service.notice[1]
    draw(panel)
    box = next(b for b, a in panel.hits if a[0] == "session")
    panel.click(box[0] + 2, box[1] + 2)
    service.flush()
    assert len(service.snapshot.rows) == 6 and panel.page == 1
    tab = next(b for b, a in panel.hits if a == ("page", 3))
    panel.click(tab[0] + 2, tab[1] + 2)
    assert panel.page == 3


def test_panel_import(panel, tmp_path):
    service, tools = panel.service, panel.tools
    assert "Nothing" in panel.key("i")[1]
    tools.answer = ""
    assert "Nothing" in panel.key("i")[1]
    tools.path = tmp_path / "game.pgn"
    tools.path.write_text("1. e4 e5 2. Nf3 *")
    panel.key("i")
    service.flush()
    assert len(service.snapshot.rows) == 3
    tools.answer = "1. d4 d5 *"
    panel.key("i")
    service.flush()
    assert [r.san for r in service.snapshot.rows] == ["d4", "d5"]
    tools.answer = f"{MIDDLE} w KQkq - 0 1"
    panel.key("i")
    service.flush()
    assert service.snapshot.position.full_fen == tools.answer
    tools.answer = "8/8/8/8/8/8/8/8 w - - 0 1"
    panel.key("i")
    service.flush()
    assert service.notice[2] and "Impossible" in service.notice[1]
    tools.path.write_bytes(b" " * 5_000_001)
    tools.answer = " "
    assert "too large" in panel.key("i")[1]


def test_missing_fields_are_supplied_by_click(panel):
    service = panel.service
    feed(service, MIDDLE)
    panel.key("w")
    service.flush()
    for name, value in (("turn", "w"), ("castling", "KQkq")):
        draw(panel)
        box = next(b for b, a in panel.hits if a == ("supply", name, value))
        panel.click(box[0] + 1, box[1] + 1)
        service.flush()
    draw(panel)
    box = next(b for b, a in panel.hits if a == ("counters",))
    panel.click(box[0] + 1, box[1] + 1)
    service.flush()
    assert service.snapshot.position.full_fen == f"{MIDDLE} w KQkq - 0 1"
    assert view.gaps(service.snapshot) == []
    service.submit(lambda t: t.set_fen("4k3/8/8/3pP3/8/8/8/4K3 w - ? ? ?"))
    service.flush()
    titles = [t for t, _ in view.gaps(service.snapshot)]
    assert titles == ["En passant?", "Counters?"]


def test_ambiguity_is_resolved_by_the_user(panel):
    service = panel.service
    fen, readings = scenarios()["several explanations"]
    service.submit(lambda t: t.set_fen(fen))
    feed(service, *(o.placement for o in readings))
    assert service.snapshot.state is Tracking.AMBIGUOUS
    panel.key("j")
    draw(panel)
    panel.show(2)
    draw(panel)
    panel.key("\r")
    service.flush()
    assert service.snapshot.rows[0].san == "a8=R"
    service.submit(lambda t: t.set_fen(fen))
    service.flush()
    assert service.snapshot.state is Tracking.AMBIGUOUS
    panel.show(1)
    draw(panel)
    box = next(b for b, a in panel.hits if a == ("option", 3))
    options = service.snapshot.options
    panel.click(box[0] + 1, box[1] + 1)
    service.flush()
    assert service.snapshot.rows[0].san == "a8=N"
    # A list that is out of date cannot be used.
    service.snapshot = service.snapshot.__class__(
        **{**service.snapshot.__dict__, "options": options}
    )
    panel._choose(0)
    service.flush()
    assert service.notice[2]


def test_accepting_the_seen_board(panel):
    service = panel.service
    feed(service, chess.Board())
    panel.key("w")
    feed(service, "8/8/8/4k3/8/8/4P3/4K3", "8/8/8/4K3/8/8/4P3/8")
    assert service.snapshot.sync is not Sync.SYNCED
    panel.show(4)
    draw(panel)
    panel.key("y")
    panel.key("y")
    service.flush()
    assert service.notice[2]  # A board without a king is never accepted.
    feed(service, "8/8/8/4k3/8/8/4P3/4K3")
    panel.key("y")
    panel.key("y")
    service.flush()
    assert service.snapshot.sync is Sync.SYNCED and service.snapshot.games == 2


def test_unsaved_moves_are_kept_at_the_end(tmp_path):
    panel = TrackingPanel(TrackingService(), tmp_path, Tools())
    feed(panel.service, chess.Board())
    panel.key("w")
    feed(panel.service, *boards("e4")[1:])
    panel.close()
    (path,) = session.saved(tmp_path)
    assert "1 moves" in session.summary(path)


def test_long_games_scroll(panel):
    knights = "Nf3 Nf6 Ng1 Ng8 " * 20
    panel.service.submit(lambda t: str(t.load_pgn(knights + "*")))
    panel.service.submit(lambda t: t._arrive(len(t.tree) - 1))
    panel.service.flush()
    panel.show(1)
    draw(panel)
    rows = [a[1] for _, a in panel.hits if a[0] == "row" and a[1] >= 0]
    assert rows[-1] == 79 and rows[0] > 20


# The live window


def test_live_window_with_tracking(world, tmp_path):
    painter, engine = world
    line = boards("e4 e5 Nf3")
    now = [line[0]]

    def frames():
        while True:
            fen = now[0].board_fen()
            yield painter.draw(Scene(fen=fen, size=480, at=(60, 40), canvas=(800, 600)))

    panel = TrackingPanel(TrackingService(), tmp_path, Tools())
    control = Controller(
        lambda *a: engine,
        lambda: ReplaySource(frames, 30),
        LiveSettings(backend="template", device="cpu"),
        listener=panel.service.feed,
    )
    app = LiveApp(control, tmp_path / "saved", True, tracking=panel)

    def until(place):
        end = perf_counter() + 20
        while panel.service.snapshot.seen != place:
            assert perf_counter() < end
            sleep(0.01)
        panel.service.flush()

    try:
        assert panel.service.snapshot.state is Tracking.PAUSED
        app.key(ord(" "))
        until(line[0].board_fen())
        app.key(ord("w"))
        for board in line[1:]:
            now[0] = board
            until(board.board_fen())
        app.render()
        app.key(ord("o"))  # Wrong side: refused, and the game stays.
        app.key(ord("o"))
        app.key(ord("t"))
        until(line[-1].board_fen())
        assert [r.san for r in panel.service.snapshot.rows] == ["e4", "e5", "Nf3"]
        tab = next(b for b, a in panel.hits if a == ("page", 1))
        app._mouse(cv2.EVENT_LBUTTONDOWN, tab[0] + 2, tab[1] + 2, 0, None)
        assert app.render().shape == (838, 1480, 3) and panel.page == 1
        app._mouse(cv2.EVENT_MOUSEWHEEL, 0, 0, 1, None)
        assert panel.ui.review == 1
        app.key(ord("1"))
        end = perf_counter() + 20
        while not control.view().state.squares:
            assert perf_counter() < end
            sleep(0.01)
        app.render()
        app._mouse(cv2.EVENT_LBUTTONDOWN, 672 + 5, 92 + 5, 0, None)
        assert app.options.selected == "a8"
        app.key(ord(" "))
        app.key(ord("2"))
        app.render()
        while panel.service.snapshot.state is not Tracking.PAUSED:
            assert perf_counter() < end
            sleep(0.01)
    finally:
        control.close()
        panel.close()


def test_live_command_can_switch_tracking_off(monkeypatch, tmp_path):
    from chessvision.live import app as live_app
    from chessvision.live import inference_engine

    made = []

    class Fake:
        def __init__(self, controller, tracking=None, **options):
            self.controller, self.tracking = controller, tracking
            made.append(self)

        def run(self):
            self.controller.close()
            if self.tracking:
                self.tracking.close()

    monkeypatch.setattr(live_app, "LiveApp", Fake)
    monkeypatch.setattr(
        inference_engine, "load_engine", lambda *a, **k: make_engine()[1]
    )
    folder = tmp_path / "pictures"
    folder.mkdir()
    base = ["--replay", str(folder), "--window", "--config", str(tmp_path / "no")]
    assert live_cli.main(base) == 0 and made[-1].tracking is not None
    assert live_cli.main([*base, "--page", "2"]) == 0 and made[-1].tracking.page == 1
    assert live_cli.main([*base, "--no-tracking"]) == 0 and made[-1].tracking is None


# Inspector and commands


def test_inspector_playback(tmp_path, monkeypatch):
    stories = inspector.demos()
    app = inspector.InspectorApp(stories)
    for key in "nnb.,n\t":
        assert app.key(ord(key))
        app.render()
    assert app.ui.page == 1 and app.count == 3
    box = next(b for b, a in app.hits if a[0] == "row")
    app._mouse(cv2.EVENT_LBUTTONDOWN, box[0] + 1, box[1] + 1, 0, None)
    app.key(ord("0"))
    app.key(ord("n"))
    app.render()
    app.key(ord("o"))
    app.key(ord(" "))
    app._due = 0
    app.render()
    assert app.count == 3 and app.playing
    app.key(ord("j"))
    assert app.index == 1 and app.count == 1 and not app.playing
    app.go(3)
    app.ui.review = 40
    app.render()
    assert app.ui.review is None and not app.key(ord("q"))
    with pytest.raises(ValueError):
        inspector.InspectorApp([])
    keys = [ord("n"), -1, ord("q")]
    for name in ("namedWindow", "setWindowTitle", "moveWindow", "setMouseCallback"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda d: keys.pop(0))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    assert main_cli.main(["track", "inspect", "--demo", "castling"]) == 0 and not keys


def test_track_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "default_root", lambda: tmp_path / "datasets")
    monkeypatch.setattr(session, "folder", lambda: tmp_path / "sessions")
    tracker = Tracker()
    tracker.look(State.STABLE, 0)
    tracker.set_fen(chess.STARTING_FEN)
    from chessvision.tracking.scenarios import seen

    for o in seen(boards(LINE)):
        tracker.observe(o)
    path = session.save(tracker)
    assert cli.main(["sessions"]) == 0 and "6 moves" in capsys.readouterr().out
    assert cli.main(["inspect", "--session", str(path), "--json"]) == 0
    (story,) = json.loads(capsys.readouterr().out)
    assert story["moves"] == LINE.split() and story["state"] in (
        "TRACKING", "MOVE_DETECTED",
    )  # fmt: skip
    pgn = tmp_path / "a.pgn"
    pgn.write_text("1. e4 e5 2. Nf3 *")
    assert cli.main(["inspect", "--pgn", str(pgn), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["moves"] == ["e4", "e5", "Nf3"]
    assert cli.main(["inspect", "--demo", "nothing"]) == 1
    assert cli.main(["inspect", "--session", str(pgn), "--json"]) == 1
    (tmp_path / "empty.json").write_text('{"observations": [], "events": []}')
    assert cli.main(["inspect", "--session", str(tmp_path / "empty.json")]) == 1
    assert cli.main(["evaluate", "stress", "--games", "0"]) == 1
    assert cli.main(["evaluate", "stress", "--games", "2", "--seed", "4"]) == 0
    reports = tmp_path / "specialist" / "tracking_reports"
    assert len(list(reports.glob("stress_*.json"))) == 1


def test_measurements_with_drawn_boards(world, tmp_path, monkeypatch, capsys):
    from chessvision.live import evaluation as live_evaluation
    from chessvision.live import inference_engine

    painter, engine = world
    settings = LiveSettings(backend="template", device="cpu")
    report = evaluation.drawn(
        engine, painter, settings, DetectionConfig(), games=2, plies=5
    )
    assert report["positions"] == report["correct_state"] == 12
    assert not report["mistakes"]

    def window(load, choice, painter, settings, detection, seconds, images, tracking):
        assert len(images) == 25 * 24
        return dict(
            fps=dict(recognition=1, display=1), median_ms=dict(active_end_to_end=1)
        )

    monkeypatch.setattr(evaluation, "window", window)
    runs = evaluation.overhead(None, (), painter, settings, None, 0, 1)["runs"]
    assert [r["page"] for r in runs] == [None, 0, 1]
    assert live_evaluation.window is not window
    # The command itself, with the measured parts replaced.
    monkeypatch.setattr(Painter, "from_theme", lambda store: painter)
    monkeypatch.setattr(inference_engine, "load_engine", lambda *a: engine)
    monkeypatch.setattr(cli, "default_root", lambda: tmp_path / "datasets")
    monkeypatch.setattr(evaluation, "drawn", lambda *a, **k: dict(ok=k))
    monkeypatch.setattr(evaluation, "overhead", lambda *a, **k: dict(ok=1))
    monkeypatch.setattr(evaluation, "overlays", lambda *a, **k: dict(ok=2))
    monkeypatch.setattr(engine, "close", lambda: None, raising=False)
    for kind in ("drawn", "overhead", "overlays"):
        assert cli.main(["evaluate", kind, "--backend", "template"]) == 0
    assert '"backend": "template"' in capsys.readouterr().out
