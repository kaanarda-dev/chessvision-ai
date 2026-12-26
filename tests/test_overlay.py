"""Badges, cursors and doubtful boards. Original shapes and project artwork only."""

import json
from dataclasses import replace

import chess
import numpy as np
import pytest
from live_fixture import make_engine, squares_of

from chessvision.engine.analysis_service import AnalysisService
from chessvision.engine.panel import EnginePanel
from chessvision.engine.position import NoPosition, from_game
from chessvision.live.app import LiveApp
from chessvision.live.confidence import uncertain
from chessvision.live.controller import View
from chessvision.live.explain import objections
from chessvision.live.models import Frame, LiveSettings, State
from chessvision.live.overlay import Evidence, Grade, examine
from chessvision.live.recognizer import Recognizer
from chessvision.live.scenes import Badge, Scene
from chessvision.live.temporal_filter import EvidenceFilter
from chessvision.tracking import pgn_exporter, session
from chessvision.tracking.diagnosis import describe, repeat
from chessvision.tracking.evaluation import overlays
from chessvision.tracking.game_state import ASSISTED, SEEN
from chessvision.tracking.panel import TrackingPanel
from chessvision.tracking.service import TrackingService
from chessvision.tracking.settings import TrackingSettings
from chessvision.tracking.tracker import Sync, Tracker, Tracking
from chessvision.tracking.view import PAGES, verdict

MATE = "e4 e5 Bc4 Nc6 Qh5 Nf6 Qxf7#".split()
FINAL = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
GREEN = (90, 170, 70)


@pytest.fixture(scope="module")
def world():
    return make_engine()


def after(moves, start=chess.STARTING_FEN) -> chess.Board:
    board = chess.Board(start)
    for san in moves:
        board.push_san(san)
    return board


def spot(square: str, orientation="white") -> tuple[int, int]:
    """Column and row on screen."""
    col, row = "abcdefgh".index(square[0]), 8 - int(square[1])
    return (col, row) if orientation == "white" else (7 - col, 7 - row)


def badge(square, orientation="white", at=(0.82, 0.18), radius=0.2, **more) -> Badge:
    col, row = spot(square, orientation)
    return Badge(col + at[0], row + at[1], radius, **more)


class Game:
    """The real recognizer and tracking service, fed with drawn pictures."""

    def __init__(self, world, size=480, orientation="white", **options):
        self.painter, engine = world
        self.base = Scene(size=size, at=(60, 40), canvas=(900, 700))
        self.base = replace(self.base, orientation=orientation)
        self.recognizer = Recognizer(engine, orientation=orientation)
        self.service = TrackingService(TrackingSettings(**options))
        self.frame, self.confirmed = 0, False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.service.close()

    def show(self, board=None, seconds=1.0, **scene):
        """Rest on one picture. Returns the snapshot of the tracker."""
        if board is not None:
            scene["fen"] = board.board_fen()
        image = self.painter.draw(replace(self.base, **scene))
        self.confirmed = False
        for _ in range(round(seconds * 30)):
            frame = Frame(image, self.frame, self.frame / 30)
            self.state = self.recognizer.process(frame)
            self.confirmed |= self.state.confirmed is not None
            self.service.feed(self.state)
            self.frame += 1
        self.service.flush()
        return self.service.snapshot

    def play(self, moves, start=chess.STARTING_FEN):
        """Play instantly without overlays."""
        self.show(chess.Board(start), 0.4)
        self.service.submit(lambda t: t.set_fen(start))
        for n in range(len(moves)):
            self.show(after(moves[: n + 1], start), 0.4)
        self.service.flush()
        return self.service.snapshot


def last(snap):
    return snap.node.record


# The reported failure.


def test_expected_position_is_correct():
    board = after(MATE)
    assert board.fen() == FINAL and board.is_checkmate()
    assert board.result() == "1-0"


@pytest.mark.parametrize(
    "size, orientation, at, radius, shape",
    [
        (480, "white", (0.82, 0.18), 0.2, "disc"),
        (480, "black", (0.82, 0.18), 0.2, "disc"),
        (400, "white", (1, 0), 0.2, "disc"),
        (640, "white", (1, 0), 0.25, "crown"),
        (600, "black", (0, 0), 0.16, "box"),
        (640, "white", (1, 0), 0.32, "disc"),  # Too large to be explained.
    ],
)
def test_mate_below_badges(world, size, orientation, at, radius, shape):
    with Game(world, size, orientation) as game:
        before = game.play(MATE[:-1])
        assert before.state in (Tracking.TRACKING, Tracking.MOVE_DETECTED)
        badges = (
            badge("e8", orientation, at, radius, shape=shape),
            badge("e1", orientation, at, radius, color=GREEN, shape="crown"),
        )
        snap = game.show(after(MATE), marked=("h5", "f7"), badges=badges)
        # The picture itself is never called confirmed.
        assert not game.confirmed and game.state.state is State.UNSTABLE
        assert last(snap).san == "Qxf7#" and last(snap).origin == ASSISTED
        assert last(snap).captured == "p"
        assert snap.position.full_fen == FINAL
        assert snap.state is Tracking.GAME_OVER and snap.sync is Sync.SYNCED
        assert snap.outcome == "1-0 checkmate"
        assert snap.counts["assisted move"] == 1
        # No recommendation is asked for, the position is known to be over.
        position = from_game(snap)
        assert position.fen == FINAL and position.board().is_checkmate()


def test_without_assistance_the_failure_returns(world):
    with Game(world, assist=False) as game:
        game.play(MATE[:-1])
        snap = game.show(after(MATE), badges=(badge("e8"), badge("e1")))
        assert snap.state is Tracking.WAITING_FOR_STABILITY
        assert last(snap).san == "Nf6"
        with pytest.raises(NoPosition):
            from_game(snap)


def test_badge_after_the_result_keeps_the_result(world):
    with Game(world) as game:
        snap = game.play(MATE)
        assert last(snap).origin == SEEN and snap.state is Tracking.GAME_OVER
        for seconds in (0.1, 1):
            snap = game.show(after(MATE), seconds, badges=(badge("e8"),))
            assert snap.state is Tracking.GAME_OVER and len(snap.rows) == 7


def test_back_from_the_end_and_forward_again(world):
    badges = badge("e8"), badge("e1")
    with Game(world) as game:
        game.play(MATE[:-1])
        game.show(after(MATE), badges=badges)
        snap = game.show(after(MATE[:-1]), 0.4)
        assert last(snap).san == "Nf6" and snap.outcome is None
        assert snap.state is Tracking.TRACKING
        assert from_game(snap).board().is_checkmate() is False
        snap = game.show(after(MATE), badges=badges)
        assert last(snap).san == "Qxf7#" and snap.state is Tracking.GAME_OVER
        assert snap.counts["forward"] == 1 and snap.variations == 0
        # A jump to the end from an earlier known position.
        game.show(chess.Board(), 0.4)
        snap = game.show(after(MATE), badges=badges)
        assert last(snap).san == "Qxf7#" and len(snap.rows) == 7


# Other endings and positions that are no ending.


def test_black_mates_white_with_loser_and_winner_badges(world):
    moves = "f3 e5 g4 Qh4#".split()
    with Game(world) as game:
        game.play(moves[:-1])
        marks = badge("e1"), badge("e8", color=GREEN, shape="crown")
        snap = game.show(after(moves), badges=marks)
        assert snap.outcome == "0-1 checkmate" and last(snap).san == "Qh4#"
        assert verdict(snap.outcome) == ("CHECKMATE", "Black wins", "Result: 0-1")


def test_a_badge_alone_never_ends_a_game(world):
    moves = "e4 e5 Qh5 Nc6 Qxf7+".split()
    with Game(world) as game:
        game.play(moves[:-1])
        # The same badges as after a mate, but this is only a check.
        snap = game.show(after(moves), badges=(badge("e8"), badge("e1")))
        assert last(snap).san == "Qxf7+" and last(snap).origin == ASSISTED
        assert snap.outcome is None and snap.check
        assert snap.state in (Tracking.TRACKING, Tracking.MOVE_DETECTED)
        # And nothing at all happens without a move.
        count = len(snap.rows)
        snap = game.show(after(moves), badges=(badge("e8", radius=0.25),))
        assert len(snap.rows) == count and snap.outcome is None


def test_stalemate_below_a_badge(world):
    start = "7k/5K2/8/6Q1/8/8/8/8 w - - 0 1"
    with Game(world) as game:
        game.play([], start)
        snap = game.show(after(["Qg6"], start), badges=(badge("h8", at=(0.2, 0.2)),))
        assert snap.outcome == "1/2-1/2 stalemate"
        assert snap.state is Tracking.GAME_OVER
        assert verdict(snap.outcome)[:2] == ("STALEMATE", "Draw")


def test_automatic_draws():
    tracker = Tracker()
    tracker.set_fen("7k/8/8/8/8/8/R7/K7 w - - 149 100")
    assert tracker.snapshot().outcome is None
    node = tracker.tree.play(tracker.current, "a2b2")
    tracker._arrive(node)
    assert tracker.snapshot().outcome == "1/2-1/2 75 moves without progress"
    tracker.set_fen(chess.STARTING_FEN)
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] * 4:
        assert tracker.snapshot().outcome is None
        tracker._arrive(tracker.tree.play(tracker.current, uci))
    assert tracker.snapshot().outcome == "1/2-1/2 fivefold repetition"


# Nothing may be accepted that was not seen.


def test_a_covered_target_is_not_guessed(world):
    with Game(world) as game:
        game.play(MATE[:-1])
        cover = badge("f7", at=(0.5, 0.5), radius=0.42)
        snap = game.show(after(MATE), badges=(cover, badge("e8")))
        assert last(snap).san == "Nf6" and snap.outcome is None
        assert snap.state is Tracking.WAITING_FOR_STABILITY and snap.assist


def test_a_held_queen_below_mate_badges_is_no_move(world):
    with Game(world) as game:
        game.play(MATE[:-1])
        board = after(MATE)
        for dx, dy in ((0.12, 0), (0, 0.2), (-0.3, 0.1), (0.5, 0.5)):
            col, row = spot("f7")
            snap = game.show(
                board,
                hidden=("f7",),
                floating=(("white_queen", col + dx, row + dy),),
                badges=(badge("e8"), badge("e1")),
            )
            assert last(snap).san == "Nf6" and snap.outcome is None


def test_contradiction_and_large_cover(world):
    with Game(world) as game:
        game.play(MATE[:-1])
        # The queen is on f7, but the bishop is gone as well.
        board = after(MATE)
        board.remove_piece_at(chess.C4)
        snap = game.show(board, badges=(badge("e8"),))
        assert last(snap).san == "Nf6"
        assert snap.assist == "No single legal move fits the visible squares."
        many = tuple(badge(s, radius=0.35, at=(1, 0)) for s in ("b2", "e5", "g3"))
        snap = game.show(after(MATE), badges=many)
        assert last(snap).san == "Nf6" and "obstructed" in snap.assist
        reasons = objections(game.state)
        assert any("partially obstructed" in r for r in reasons)


def test_highlights_dots_and_cursor(world):
    moves = "e4 e5 Bc4 Nc6 Qh5 Nf6 Qxf7#".split()
    with Game(world) as game:
        game.play(moves[:2])
        col, row = spot("b7")
        snap = game.show(
            after(moves[:3]),
            marked=("f1", "c4"),
            dots=("a6", "h3"),
            check="e8",
            cursor=(col + 0.9, row + 0.3),
        )
        assert last(snap).san == "Bc4"


# Parts.


def test_badge_is_told_from_a_held_piece(world):
    painter, engine = world
    s = LiveSettings()
    base = Scene(fen=after(MATE).board_fen(), size=480, at=(60, 40), canvas=(800, 600))

    def grade(scene):
        squares, _ = squares_of(painter, scene)
        result = engine.classify(squares)
        reasons = uncertain(result, squares, s, engine.placement)
        before = squares.copy()
        found = examine(result, squares, reasons, s, engine.placement)
        assert np.array_equal(squares, before) and found.ids is result.ids
        return found, reasons

    found, reasons = grade(replace(base, badges=(badge("e8"),)))
    assert reasons[4] and found.grades[4] == Grade.PARTLY and not found.hidden
    assert len(found.overlays) == 1 and found.marked[4]
    held = replace(base, hidden=("e8",), floating=(("black_king", 4.15, 0.05),))
    found, _ = grade(held)
    assert found.grades[4] == Grade.HIDDEN
    squares, _ = squares_of(painter, base)
    result = engine.classify(squares)
    blind = examine(result, squares, ((),) * 63 + (("crossing",),), s, None)
    assert blind.hidden == 1 and not blind.overlays


def test_evidence_must_rest():
    def make(ids, hidden=()):
        grades = np.zeros(64, int)
        grades[list(hidden)] = Grade.HIDDEN
        return Evidence(ids, grades, (), np.zeros(64, bool))

    f = EvidenceFilter(LiveSettings())
    a = np.zeros(64, int)
    steady = [f.update(make(a, [5]), i / 10).steady for i in range(7)]
    assert steady == [False] * 5 + [True] * 2
    changed = np.zeros(64, bool)
    changed[5] = True
    f.touch(changed)  # A blinking badge on a hidden square.
    f.compare(a)
    assert f.last.steady
    changed[6] = True
    f.touch(changed)
    assert not f.last.steady and not f.update(make(a, [5]), 0.8).steady
    b = a.copy()
    b[7] = 3
    f.compare(b)
    assert not f.last.steady


def test_measurement_with_project_artwork(world):
    painter, engine = world
    report = overlays(engine, painter, LiveSettings(), None, games=4, seed=1)
    assert report["wrong"] == [] and report["mates"] == {"doubtful, right": 4}
    assert all(k.endswith("nothing accepted") for k in report["held"])


def test_reasons_and_pages(world):
    """The window tells raw, validated and analyzed boards apart."""
    painter, _ = world
    with Game(world, assist=False) as game:
        game.play(MATE[:-1])
        panel = TrackingPanel(game.service, tools=object())
        engine = EnginePanel(AnalysisService(), object())  # Never opened.
        panel.engine, engine.visible = engine, True
        panel.pages = PAGES + ("Engine", "Diagnostics")
        image = painter.draw(game.base)

        def pictures(**scene):
            game.show(after(MATE), **scene)
            frame = Frame(image, 1, 0.0, game.state.epoch)
            view = View(frame, game.state, True, None, None, None, None)
            out = []
            for page in (1, 5):
                panel.ui.page = page
                out.append(panel.compose(view, "white", "", "", (0, 0, 0), False))
            return out, engine.update(game.service.snapshot, None)[1]

        first, reason = pictures(badges=(badge("e8"),))
        assert reason == "Suspected overlay on e8"
        # The same reading below a badge, now explained, shows the result.
        game.service.submit(lambda t: setattr(t, "settings", TrackingSettings()))
        game.recognizer.reset()
        game.show(chess.Board(), 0.1)
        second, reason = pictures(badges=(badge("e8"),))
        assert game.service.snapshot.outcome == "1-0 checkmate" and not reason
        assert all((a != b).any() for a, b in zip(first, second, strict=True))


def test_settings_reject_nonsense():
    with pytest.raises(ValueError):
        TrackingSettings(assist=1)
    with pytest.raises(ValueError):
        TrackingSettings(max_hidden=40)
    with pytest.raises(ValueError):
        LiveSettings(assist_ms=5)


# Diagnosis, sessions and export.


def test_saved_failure_is_repeated_offline(world, tmp_path):
    settings = TrackingSettings(assist=False)
    with Game(world, assist=False) as game:
        game.play(MATE[:-1])
        scene = dict(marked=("h5", "f7"), badges=(badge("e8"), badge("e1")))
        snap = game.show(after(MATE), **scene)
        image = game.painter.draw(
            replace(game.base, fen=after(MATE).board_fen(), **scene)
        )

        class Panel:
            page = 0

            def diagnosis(self, state):
                return describe(snap, state, settings)

        class Control:
            def view(self):
                frame = Frame(image, 1, 0.0, game.state.epoch)
                return type("V", (), dict(frame=frame, state=game.state, engine=None))

        app = LiveApp(Control(), folder=tmp_path, tracking=Panel())
        app.canvas = np.zeros((10, 10, 3), np.uint8)
        app._save()
    folder = next(tmp_path.iterdir())
    assert len(list((folder / "squares").glob("*.png"))) == 64
    assert (folder / "board.png").is_file()
    saved = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    assert saved["reasons"] == ["Suspected overlay on e8 e1"]
    square = next(s for s in saved["squares"] if s["square"] == "e8")
    assert square["top"][0][0] == "black king" and square["uncertain"]
    assert square["grade"] == "partly" and not saved["confirmed"]
    assert saved["tracking"]["previous_validated"].endswith("KQkq - 4 4")
    changed = saved["tracking"]["changed_squares"]
    assert changed["f7"] == dict(
        previous_validated="black pawn", observed="white queen"
    )
    assert set(changed) == {"f7", "h5"}
    engine = world[1]
    report = repeat(folder, engine, LiveSettings(), None, TrackingSettings())
    assert report["state"] == "UNSTABLE" and report["evidence_steady"]
    assert set(report["doubtful"]) == {"e8", "e1"}
    assert report["rules"]["comparison"]["accepted"] == ("h5f7",)
    assert report["rules"]["outcome"] == "1-0 checkmate"
    json.dumps(report)


def test_origin_survives_saving_and_export(world, tmp_path):
    with Game(world) as game:
        game.play(MATE[:-1])
        game.show(after(MATE), badges=(badge("e8"),))
        tracker = game.service.tracker
        path = session.save(tracker, tmp_path)
        other = Tracker()
        session.load(other, path)
        assert other.tree[other.current].record.origin == ASSISTED
        assert other.log[-1].assisted and "e8" in other.log[-1].unclear
        text = pgn_exporter.write(tracker.tree, tracker.current)
        assert '[Result "1-0"]' in text and "read with doubts" in text
