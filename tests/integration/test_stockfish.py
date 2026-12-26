"""The real engine. Skipped where Stockfish is not installed, for example in CI.

Only positions with one proven answer check a move. Scores are compared by
sign and kind, never by an exact number.
"""

from time import perf_counter, sleep

import chess
import pytest

from chessvision.engine.analysis_service import AnalysisService
from chessvision.engine.engine_config import CUSTOM, EngineSettings, SearchLimits
from chessvision.engine.engine_events import EngineState
from chessvision.engine.installation import NotInstalled, digest, find
from chessvision.engine.position import AnalysisPosition, from_fen

try:
    INSTALLED = find()
except NotInstalled:
    INSTALLED = None
pytestmark = [
    pytest.mark.stockfish,
    pytest.mark.skipif(INSTALLED is None, reason="Stockfish is not installed"),
]
FAST = SearchLimits(CUSTOM, time_ms=300)
S = EngineState


@pytest.fixture(scope="module")
def service():
    service = AnalysisService(EngineSettings(threads=2, hash_mb=64))
    service.open()
    service.wait(S.READY)
    yield service
    service.close()


def analyze(service, fen, limits=FAST):
    position = fen if isinstance(fen, AnalysisPosition) else from_fen(fen)
    wanted = service.request(position, limits)
    result = service.wait(S.COMPLETED).result
    assert result.request.id == wanted and result.final
    for c in result.lines:  # Every move of every line is legal.
        board = position.board()
        for uci, san in zip(c.uci, c.san, strict=True):
            assert board.parse_san(san).uci() == uci
            board.push_uci(uci)
    return result


def test_identity(service):
    status = service.status
    assert "Stockfish" in status.identity.name and status.identity.network
    assert {"Threads", "Hash", "MultiPV", "UCI_ShowWDL"} <= set(status.identity.options)
    if INSTALLED.sha256:
        assert digest(INSTALLED.path) == INSTALLED.sha256


@pytest.mark.parametrize(
    "fen, move, score",
    [
        # Back rank mate, and the same with colors exchanged.
        ("6k1/5ppp/8/8/8/8/8/K2R4 w - - 0 1", "d1d8", "+M1"),
        ("k2r4/8/8/8/8/8/5PPP/6K1 b - - 0 1", "d8d1", "-M1"),
        # Smothered mate, the only mate in one.
        ("6rk/6pp/8/6N1/8/8/8/K7 w - - 0 1", "g5f7", "+M1"),
        # Philidor's queen sacrifice, mate in two.
        ("5r1k/6pp/7N/8/2Q5/8/8/K7 w - - 0 1", "c4g8", "+M2"),
    ],
)
def test_proven_answers(service, fen, move, score):
    result = analyze(service, fen)
    assert (result.best.move, result.score.text()) == (move, score)


def test_side_and_perspective(service):
    queen = "4k3/8/8/8/8/8/8/3QK3 {} - - 0 1"
    for turn in "wb":
        assert analyze(service, queen.format(turn)).score.share > 0.9
        mirrored = chess.Board(queen.format(turn)).mirror().fen()
        assert analyze(service, mirrored).score.share < 0.1
    result = analyze(service, chess.STARTING_FEN)
    assert result.score.kind == "cp" and abs(result.score.value) < 100
    wdl = result.best.wdl
    assert wdl.win + wdl.draw + wdl.loss == 1000


def test_lines_are_different_and_ordered(service):
    limits = SearchLimits(CUSTOM, depth=12, time_ms=None, multipv=5)
    result = analyze(service, chess.STARTING_FEN, limits)
    assert len({c.move for c in result.lines}) == 5 and result.depth >= 12
    values = [c.score.value for c in result.lines]
    assert values == sorted(values, reverse=True)
    single = analyze(service, "7k/8/8/8/8/8/1r6/K7 w - - 0 1", limits)
    assert [c.move for c in single.lines] == ["a1b2"]


def test_repetition_reaches_the_engine(service):
    """White is a queen up. Only the known past makes one move a draw."""
    start = "7k/8/8/8/8/8/8/KQ6 w - - 0 1"
    moves = ("b1b2", "h8g8", "b2b1", "g8h8", "b1b2", "h8g8", "b2b1", "g8h8")
    position = AnalysisPosition(start, moves[:-1])
    # Black to move can repeat for the third time and is saved by that alone.
    known = analyze(service, position, SearchLimits(CUSTOM, time_ms=500, multipv=5))
    assert known.best.move == "g8h8" and known.score.value == 0
    fresh = analyze(service, position.fen, SearchLimits(CUSTOM, time_ms=500))
    assert fresh.score.share > 0.9


def test_rapid_changes_and_recovery(service):
    line = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7".split()
    board, moves = chess.Board(), []
    for san in line:
        moves.append(board.push_san(san).uci())
    deep = SearchLimits(CUSTOM, time_ms=30_000)
    for n in [*range(len(moves) + 1), *range(len(moves), -1, -1)] * 3:
        position = AnalysisPosition(chess.STARTING_FEN, tuple(moves[:n]))
        last = service.request(position, deep)
        sleep(0.01)
    end = perf_counter() + 5
    while (r := service.status.result) is None or r.request.id != last:
        assert perf_counter() < end
        sleep(0.001)
    service._engine.kill()  # As if the process had crashed.
    end = perf_counter() + 20
    while not (service.status.restarts and service.status.result):
        assert perf_counter() < end
        sleep(0.01)
    assert service.status.result.request.id == last
    service.cancel()
    assert analyze(service, chess.STARTING_FEN).lines
