"""Phase 10 rules and history. No pictures, no window, no saved user data."""

import random
from dataclasses import replace

import chess
import numpy as np
import pytest

from chessvision.core.config import load_config
from chessvision.live.models import State as Visual
from chessvision.tracking import board_converter as convert
from chessvision.tracking import pgn_exporter, session
from chessvision.tracking.events import Kind, Observation
from chessvision.tracking.fen_manager import (
    STANDARD,
    FenError,
    from_placement,
    parse,
    possible_en_passant,
    supply,
)
from chessvision.tracking.move_detector import Trace, detect
from chessvision.tracking.recovery import Budget, branches, two_plies
from chessvision.tracking.scenarios import boards, scenarios, seen
from chessvision.tracking.settings import TrackingSettings, load_settings
from chessvision.tracking.stress import FAULTS, random_line, stress
from chessvision.tracking.tracker import Sync, Tracker, Tracking

START = chess.STARTING_FEN
LINE = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6"
MIDDLE = "r3k2r/pppq1ppp/2n5/3pP3/8/2N5/PPPQ1PPP/R3K2R"


def make(fen=START, **settings):
    tracker = Tracker(TrackingSettings(**settings))
    tracker.look(Visual.STABLE, 0.0)
    if fen:
        tracker.set_fen(fen)
    return tracker


def show(tracker, *positions, first=None):
    """Give confirmed boards one second apart. Returns the last decision."""
    n = tracker.last_id + 1 if first is None else first
    decision = None
    for i, board in enumerate(positions):
        place = board if isinstance(board, str) else board.board_fen()
        tracker.look(Visual.STABLE, float(n + i))
        decision = tracker.observe(Observation(n + i, float(n + i), place, 0.99))
        tracker.tick(n + i + 0.9)
    return decision


def sans(tracker):
    return [r.san for r in tracker.rows()]


# Conversion


def test_conversion_in_both_directions():
    for side in ("white", "black"):
        for fen in (START, MIDDLE):
            place = fen.split()[0]
            ids = np.array(convert.to_ids(place, side))
            assert convert.to_placement(ids, side) == place
    white = np.array(convert.to_ids(START.split()[0], "white"))
    assert white[0] == 10 and white[60] == 6  # Black rook a8, white king e1.
    assert convert.to_placement(white[::-1], "black") == START.split()[0]
    assert convert.turned(convert.turned(MIDDLE)) == MIDDLE
    for bad in (np.zeros(63), np.full(64, 13), np.full(64, -1)):
        with pytest.raises(ValueError):
            convert.to_placement(bad, "white")
    with pytest.raises(ValueError):
        convert.to_placement(np.zeros(64, int), "north")


def test_difference_names_squares():
    a, b = boards("e4")
    gap = convert.difference(convert.signature(a), convert.signature(b))
    assert convert.names(gap) == ("e2", "e4")


# FEN


def test_fen_round_trip_and_convention():
    rng = random.Random(1)
    board = chess.Board()
    for move in random_line(rng, 80):
        board.push(move)
        position = parse(board.fen())
        assert position.complete and position.full_fen == board.fen(en_passant="legal")
        assert parse(position.describe()) == position
    # A double step without a possible capture leaves no target square.
    assert parse(boards("e4")[1].fen(en_passant="fen")).field("en_passant") == "-"
    assert parse(boards("e4 a6 e5 d5")[-1].fen()).field("en_passant") == "d6"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "a b",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4K2R w Q - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - -1 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 0",
        "4k3/8/8/8/8/8/8/4K3 x - - 0 1",
        "k7/8/8/8/8/8/8/K6r b - - 0 1",
        "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/3KK3",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP",
    ],
)
def test_impossible_fens(text):
    with pytest.raises(FenError):
        parse(text)


def test_unknown_fields_stay_unknown():
    position = from_placement(MIDDLE)
    assert position.unknown == {"turn", "castling", "halfmove", "fullmove"}
    assert position.full_fen is None and position.describe() == f"{MIDDLE} ? ? - ? ?"
    assert position.assumed == "KQkq"
    done = supply(position, turn="w", castling="Kq", halfmove="3", fullmove="20")
    assert done.full_fen == f"{MIDDLE} w Kq - 3 20"
    with pytest.raises(FenError):
        supply(position, turn="sideways")
    with pytest.raises(FenError):
        supply(position, colour="w")
    # Only the side in check can be to move.
    checked = from_placement("4k3/8/8/8/8/8/8/K3R3")
    assert checked.field("turn") == "b" and "castling" not in checked.unknown
    with pytest.raises(FenError):
        from_placement("k3R3/8/8/8/8/8/8/K3r3")
    # A pawn that may have just moved two squares.
    passant = from_placement("4k3/8/8/3pP3/8/8/8/4K3")
    assert "en_passant" in passant.unknown
    board = passant.board()
    assert possible_en_passant(board) == [chess.D6]
    assert supply(passant, turn="w").unknown >= {"en_passant"}


# Moves


@pytest.mark.parametrize("name", list(scenarios()))
def test_scenarios(name):
    fen, readings = scenarios()[name]
    tracker = make(fen)
    for o in readings:
        show(tracker, o.placement)
    snap = tracker.snapshot()
    tracker.tree.verify()
    expected = {
        "castling": ("O-O-O", Tracking.TRACKING),
        "en passant": ("cxd6", Tracking.TRACKING),
        "promotion": ("gxh1=Q+", Tracking.TRACKING),
        "one step back and forward": ("Nc6", Tracking.TRACKING),
        "fast browsing": ("Nf6", Tracking.TRACKING),
        "one missed position": ("Nf6", Tracking.TRACKING),
        "too many missed positions": ("e5", Tracking.TRACKING),
        "new branch": ("Bc4", Tracking.TRACKING),
        "several explanations": (None, Tracking.AMBIGUOUS),
        "wrong reading": ("Nf3", Tracking.TRACKING),
        "missing king": ("Nf3", Tracking.TRACKING),
        "checkmate": ("Qh4#", Tracking.GAME_OVER),
    }[name]
    record = snap.node.record
    tracker.now += 2  # MOVE_DETECTED is shown only for a moment.
    assert (record.san if record else None, tracker.state(snap.outcome)) == expected


@pytest.mark.parametrize("piece", "qrbn")
def test_every_promotion_is_told_apart(piece):
    tracker = make("4k3/P7/8/8/8/8/8/4K3 w - - 5 40")
    board = tracker.tree[0].position.board()
    board.push_uci("a7a8" + piece)
    decision = show(tracker, board)
    record = tracker.snapshot().node.record
    assert decision.accepted == ("a7a8" + piece,) and record.promotion == piece
    assert tracker.snapshot().position.full_fen == board.fen()


def test_move_record_is_complete():
    tracker = make("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 12")
    show(tracker, "4k3/8/3P4/8/8/8/8/4K3")
    r = tracker.snapshot().node.record
    assert (r.number, r.side, r.source, r.target) == (12, "white", "e5", "d6")
    assert (r.piece, r.captured, r.uci, r.san) == ("P", "p", "e5d6", "exd6")
    assert r.fen_before.endswith("d6 0 12") and r.fen_after.endswith("b - - 0 12")
    assert r.time == 0.0 and r.observation == 0 and r.validated and r.shown


def test_game_end():
    tracker = make("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    show(tracker, "7k/5Q2/5K2/8/8/8/8/8")
    snap = tracker.snapshot()
    assert snap.outcome == "1/2-1/2 stalemate" and snap.state is Tracking.GAME_OVER
    tracker = make("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    show(tracker, "7k/6Q1/5K2/8/8/8/8/8")
    assert tracker.snapshot().outcome == "1-0 checkmate"
    assert tracker.snapshot().check
    tracker = make("7k/6R1/5K2/8/8/8/8/8 b - - 0 1")
    show(tracker, "8/6k1/5K2/8/8/8/8/8")
    assert tracker.sync is not Sync.SYNCED  # The rook is protected.
    tracker = make("7k/6R1/8/8/8/8/8/K7 b - - 0 1")
    show(tracker, "8/6k1/8/8/8/8/8/K7")
    assert tracker.snapshot().outcome == "1/2-1/2 insufficient material"


def test_a_pinned_piece_cannot_move():
    tracker = make("4k3/4r3/8/8/8/8/4N3/4K3 w - - 0 1")
    decision = show(tracker, "4k3/4r3/8/8/8/2N5/8/4K3")
    assert decision.result == "unexplained" and not tracker.rows()


def test_trace_explains_every_candidate():
    trace = Trace()
    (match,) = detect(STANDARD, boards("e4")[1].board_fen(), trace)
    assert match.san == "e4" and len(trace.candidates) == 20
    assert [c.uci for c in trace.candidates if c.fits] == ["e2e4"]
    assert all(c.reason for c in trace.candidates if not c.fits)
    # Loose en passant masks must not matter without a trace.
    position = parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert detect(position, "4k3/8/8/3pP3/8/8/4K3/8")[0].san == "Ke2"


# Readings that must not change anything


def test_old_and_repeated_frames():
    line = boards(LINE)
    tracker = make()
    show(tracker, *line[:3])
    size = len(tracker.tree)
    assert tracker.observe(Observation(2, 9.0, line[1].board_fen())) is None
    assert tracker.observe(Observation(1, 9.0, line[1].board_fen())) is None
    assert tracker.observe(Observation(50, 0.5, line[1].board_fen())) is None
    assert tracker.observe(Observation(51, 9.0, line[2].board_fen())) is None
    assert len(tracker.tree) == size and sans(tracker) == ["e4", "e5"]
    assert tracker.counts["old readings ignored"] == 3
    assert tracker.counts["repeated readings"] == 1


def test_visual_states_never_change_the_game():
    tracker = make()
    show(tracker, *boards(LINE)[:4])
    node = tracker.current
    for visual, state in (
        (Visual.LOST, Tracking.BOARD_LOST),
        (Visual.SEARCHING, Tracking.BOARD_LOST),
        (Visual.UNSTABLE, Tracking.WAITING_FOR_STABILITY),
        (Visual.PAUSED, Tracking.PAUSED),
    ):
        tracker.look(visual, 50.0)
        assert tracker.snapshot().state is state and tracker.current == node
    empty = Tracker()
    states = []
    for visual in (Visual.PAUSED, Visual.SEARCHING, Visual.ANALYZING, Visual.STABLE):
        empty.look(visual, 1.0)
        states.append(empty.state())
    assert states == [
        Tracking.PAUSED,
        Tracking.WAITING_FOR_BOARD,
        Tracking.WAITING_FOR_STABILITY,
        Tracking.UNINITIALIZED,
    ]


def test_grace_time_before_desynchronization():
    tracker = make()
    broken = boards("e4")[1].copy()
    broken.remove_piece_at(chess.H2)
    tracker.look(Visual.STABLE, 1.0)
    tracker.observe(Observation(1, 1.0, broken.board_fen()))
    assert tracker.state() is Tracking.RECOVERING
    tracker.tick(1.5)
    assert tracker.sync is Sync.PENDING
    tracker.tick(1.9)
    assert tracker.state() is Tracking.DESYNCHRONIZED
    snap = tracker.snapshot()
    assert set(snap.differs) == {"e2", "e4", "h2"}
    assert snap.position.full_fen == START  # The last validated state is kept.
    show(tracker, chess.Board())
    assert tracker.sync is Sync.SYNCED


def test_turned_board_is_recognized_as_such():
    tracker = make()
    place = convert.turned(chess.STARTING_BOARD_FEN)
    assert "Press O" in show(tracker, place).reason
    assert tracker.sync is not Sync.SYNCED
    show(tracker, chess.STARTING_BOARD_FEN)
    assert tracker.sync is Sync.SYNCED and not tracker.rows()


# Starting a game


def test_new_game_needs_a_confirmed_board():
    tracker = Tracker()
    with pytest.raises(ValueError, match="No confirmed board"):
        tracker.new_game()
    with pytest.raises(ValueError):
        tracker.supply(turn="w")
    tracker = make(None)
    decision = show(tracker, chess.Board())
    assert decision.result == "recognized"
    assert tracker.state() is Tracking.POSITION_RECOGNIZED and tracker.current is None
    tracker.new_game()
    assert tracker.snapshot().position == STANDARD


def test_unknown_start_learns_from_moves():
    tracker = make(None)
    show(tracker, MIDDLE)
    tracker.new_game()
    assert tracker.snapshot().turn is None and not tracker.snapshot().position.complete
    with pytest.raises(ValueError, match="incomplete"):
        pgn_exporter.write(tracker.tree, tracker.current)
    board = chess.Board(f"{MIDDLE} b KQkq - 0 1")
    board.push_san("O-O")
    show(tracker, board)
    position = tracker.snapshot().position
    assert position.field("turn") == "w" and position.field("castling") is None
    assert position.field("fullmove") is None
    assert tracker.rows()[0].label == "?..."
    with pytest.raises(ValueError, match="without moves"):
        tracker.tree.replace_root(0, STANDARD)


def test_completing_a_start_makes_the_fen_complete():
    tracker = make(None)
    show(tracker, MIDDLE)
    tracker.new_game()
    for values in (
        dict(turn="w"),
        dict(castling="KQkq"),
        dict(halfmove="0", fullmove="1"),
    ):
        assert tracker.snapshot().position.full_fen is None
        tracker.supply(**values)
    assert tracker.snapshot().position.full_fen == f"{MIDDLE} w KQkq - 0 1"


def test_a_fen_that_does_not_fit_is_reported():
    tracker = make()
    show(tracker, *boards("e4"))
    tracker.set_fen(f"{MIDDLE} w - - 0 1")
    assert tracker.sync is not Sync.SYNCED and "does not fit" in tracker.hint
    tracker.resynchronize()
    assert tracker.sync is Sync.SYNCED
    with pytest.raises(ValueError, match="already"):
        tracker.resynchronize()
    assert tracker.snapshot().games == 3  # Nothing was thrown away.


# History and recovery


def test_undo_redo_and_branches_keep_everything():
    line, other = boards(LINE), boards("e4 e5 Bc4 Nf6")
    tracker = make()
    show(tracker, *line, line[2], other[3], other[4])
    assert sans(tracker) == ["e4", "e5", "Bc4", "Nf6"]
    assert tracker.snapshot().variations == 1
    show(tracker, line[4])  # The first line is still known.
    assert tracker.counts["jump"] == 2
    assert sans(tracker) == LINE.split()
    show(tracker, line[3])
    assert tracker.events[-1].kind is Kind.UNDO
    assert [r.future for r in tracker.rows()] == [False] * 3 + [True] * 5


def test_repeated_placements():
    """After Ng1 and Ng8 the pieces look like the start, but four moves passed."""
    line = boards("Nf3 Nf6 Ng1 Ng8 e4")
    tracker = make()
    show(tracker, *line)
    position = tracker.snapshot().position
    assert position.field("fullmove") == "3" and len(tracker.rows()) == 5
    show(tracker, line[4])
    assert tracker.snapshot().node.record.san == "Ng8"
    show(tracker, line[2])  # A jump over one position to a unique placement.
    assert tracker.snapshot().node.record.san == "Nf6"


def test_a_jump_to_a_repeated_placement_asks():
    line = boards("Nf3 Nf6 Ng1 Ng8 e4 e5 d4")
    tracker = make()
    decision = show(tracker, *line, line[0])
    assert decision.result == "ambiguous"
    assert {o.text for o in decision.options} == {"back to start", "back to 2... Ng8"}
    with pytest.raises(ValueError):
        tracker.choose(7)
    tracker.choose(1)
    assert tracker.snapshot().node.record.san == "Ng8" and tracker.sync is Sync.SYNCED


def test_choosing_marks_moves_as_recovered():
    fen, readings = scenarios()["several explanations"]
    tracker = make(fen)
    show(tracker, *(o.placement for o in readings))
    tracker.choose(0)
    assert [r.origin for r in tracker.rows()] == ["recovered"] * 2
    path = tracker.tree.path(tracker.current)
    assert [tracker.tree[n].record.shown for n in path[1:]] == [False, True]
    text = pgn_exporter.write(tracker.tree, tracker.current)
    assert "recovered, not seen" in text


def test_search_limits():
    line = boards("e4 e5 Nf3")
    target = line[2].board_fen()
    good = Budget(20_000, 5_000)
    assert len(two_plies(STANDARD, target, good)) == 1 and 0 < good.used <= 20
    small = Budget(3, 5_000)
    assert two_plies(STANDARD, target, small) == [] and small.exhausted
    late = Budget(100, 1, clock=iter(range(100)).__next__)
    assert two_plies(STANDARD, target, late) == [] and late.exhausted
    none = Budget(0, 5_000)
    assert branches([(0, STANDARD)], line[1].board_fen(), none) == []
    tracker = make(max_candidates=3)
    assert "limit" in show(tracker, target).reason
    assert tracker.counts["searches stopped by the limit"] == 1
    tracker = make(recovery=False)
    assert show(tracker, target).stage == "one move" and not tracker.rows()


# PGN


def test_pgn_round_trip():
    tracker = make()
    first, second = boards(LINE), boards("e4 c5 Nf3")
    show(tracker, *first, first[1], *second[2:])
    text = pgn_exporter.write(tracker.tree, tracker.current)
    assert '[White "?"]' in text and "1. e4 c5" in text and "( 1... e5" in text
    other = Tracker()
    assert other.load_pgn(text) == 1
    assert {n.position.fen for n in other.tree.nodes} == {
        n.position.fen for n in tracker.tree.nodes
    }
    assert sans(other)[:3] == ["e4", "c5", "Nf3"]
    fen, readings = scenarios()["promotion"]
    custom = make(fen)
    show(custom, *(o.placement for o in readings))
    text = pgn_exporter.write(custom.tree, custom.current)
    assert '[SetUp "1"]' in text and f'[FEN "{fen}"]' in text
    assert Tracker().load_pgn(text) == 1


def test_bad_pgn_changes_nothing():
    tracker = make()
    show(tracker, *boards("e4"))
    size = len(tracker.tree)
    for text in ("", "hello", "1. e4 e4", '[Variant "Atomic"]\n\n1. e4 *'):
        with pytest.raises(ValueError):
            tracker.load_pgn(text)
    bad = '[SetUp "1"]\n[FEN "8/8/8/8/8/8/8/8 w - - 0 1"]\n\n*'
    with pytest.raises(ValueError):
        tracker.load_pgn(bad)
    assert len(tracker.tree) == size and sans(tracker) == ["e4"]


def test_an_imported_game_makes_every_jump_known():
    line = boards(LINE)
    tracker = make()
    tracker.load_pgn(f"1. {LINE.replace(' ', ' ', 1)} *".replace("1. ", "", 1))
    show(tracker, line[7], line[2], line[5])
    assert tracker.sync is Sync.SYNCED and tracker.snapshot().node.record.san == "Bb5"
    assert tracker.counts["recovered move"] == 0


# Sessions


def test_session_round_trip(tmp_path):
    tracker = make()
    line = boards(LINE)
    show(tracker, *line, line[3], line[8])
    path = session.save(tracker, tmp_path)
    other = Tracker()
    session.load(other, path)
    a, b = session.dump(tracker), session.dump(other)
    a.pop("saved_at"), b.pop("saved_at")
    assert a == b and other.sync is Sync.SYNCED
    show(other, line[8], line[7])
    assert other.snapshot().node.record.san == "Ba4"
    assert session.saved(tmp_path) == [path] and "8 moves" in session.summary(path)
    exported = session.export(tracker, tmp_path)
    assert exported.parent == tmp_path / "exports"
    assert not [p for p in tmp_path.rglob("*") if p.suffix in (".png", ".jpg")]
    with pytest.raises(ValueError):
        session.export(Tracker(), tmp_path)


def test_changed_sessions_are_refused(tmp_path):
    tracker = make()
    show(tracker, *boards("e4 e5"))
    good = session.dump(tracker)

    def broken(change):
        data = session.dump(tracker)
        change(data)
        return data

    wrong = START.replace("KQkq", "-")
    for change in (
        lambda d: d.update(format=9),
        lambda d: d.pop("nodes"),
        lambda d: d.update(current=99),
        lambda d: d["nodes"][1].update(parent=5),
        lambda d: d["nodes"][1]["move"].update(uci="d2d4"),
        lambda d: d["nodes"][0]["position"].update(fen="8/8/8/8/8/8/8/8 w - - 0 1"),
        lambda d: d["nodes"][1]["position"].update(fen=wrong),
        lambda d: d.update(preferred=[[0, 2]]),
    ):
        other = make()
        with pytest.raises(ValueError):
            session.restore(other, broken(change))
        assert len(other.tree) == 1
    session.restore(make(), good)
    file = tmp_path / "x" / "session.json"
    file.parent.mkdir()
    file.write_text("{")
    with pytest.raises(ValueError):
        session.load(make(), file)
    assert "unreadable" in session.summary(file)


# Settings


def test_settings(tmp_path):
    assert load_settings(tmp_path / "none.yaml") == TrackingSettings()
    path = tmp_path / "config.yaml"
    for text in (
        "tracking: {grace_ms: -1}",
        "tracking: {enabled: 1}",
        "tracking: {recovery: maybe}",
        "tracking: {typo: 1}",
        "tracking: []",
        "tracking: {",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            load_settings(path)
    path.write_text("tracking: {grace_ms: 100}")
    assert load_settings(path) == replace(TrackingSettings(), grace_ms=100)
    from pathlib import Path

    root = Path(__file__).parents[1] / "config.yaml"
    assert load_settings(root) == TrackingSettings()
    assert load_config(root)


# Stress


def test_stress_against_the_truth():
    """More than 100 games and 1,000 transitions with every kind of fault."""
    # The time limit is lifted, so that a busy computer cannot change results.
    settings = TrackingSettings(max_search_ms=5_000)
    report = stress(games=104, plies=24, rate=0.3, seed=11, settings=settings)
    c = report["results"]
    assert report["half_moves"] >= 1_000 and set(report["faults"]) == set(FAULTS)
    assert c["accepted and correct"] >= 1_000
    assert c["wrong readings kept out"] == c["wrong readings shown"] > 50
    assert "repeated or late frame changed the game" not in c
    assert "ambiguous without the truth" not in c
    wrong = c["accepted transitions"] - c["accepted and correct"]
    assert wrong == len(report["examples"])
    # Missed positions can have a shorter legal explanation. Nothing else may.
    assert all(
        e.startswith(("many positions", "one position", "several", "jump"))
        for e in report["examples"]
    )
    assert wrong <= 0.002 * c["accepted transitions"]


def test_faultless_games_are_followed_exactly():
    report = stress(games=20, plies=60, rate=0.0, seed=5)
    c = report["results"]
    assert not report["examples"] and "unexplained true position" not in c
    assert c["accepted and correct"] == report["half_moves"] > 1_000
    kinds = report["move_kinds"]
    assert kinds["castling short"] and kinds["en passant"]


def test_seen_uses_plain_text_too():
    assert seen([MIDDLE])[0].placement == MIDDLE
