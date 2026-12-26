"""Offline measurements with drawn boards: whole chain and cost in the window."""

import random
from dataclasses import replace
from time import perf_counter

import chess
import psutil

from chessvision.live.evaluation import window
from chessvision.live.models import Frame, State
from chessvision.live.recognizer import Recognizer
from chessvision.live.scenes import Scene

from .board_converter import to_placement
from .events import Observation
from .fen_manager import text_of
from .service import TrackingService
from .stress import random_line
from .tracker import Sync, Tracker

FPS, HOLD = 30, 10  # Ten drawn frames per position are a third of a second.


def drawn(engine, painter, settings, detection, games=5, plies=60, seed=7) -> dict:
    """Picture, detection, network, rules. Every second game is turned."""
    rng, frame = random.Random(seed), 0
    out = dict(positions=0, confirmed=0, correct_state=0, wrong_state=0)
    mistakes = []
    for number in range(games):
        side = "black" if number % 2 else "white"
        board, tracker = chess.Board(), Tracker()
        recognizer = Recognizer(engine, settings, detection, side)
        tracker.set_fen(board.fen())
        for move in [None, *random_line(rng, plies)]:
            if move:
                board.push(move)
            scene = Scene(
                fen=board.board_fen(), size=640, at=(80, 60), canvas=(900, 800),
                orientation=side,
            )  # fmt: skip
            image = painter.draw(scene)
            for _ in range(HOLD):
                frame += 1
                state = recognizer.process(Frame(image, frame, frame / FPS))
                tracker.look(state.state, frame / FPS)
                if state.confirmed is not None:
                    place = to_placement(state.confirmed, side)
                    tracker.observe(
                        Observation(
                            frame, frame / FPS, place, state.recognition_confidence
                        )
                    )
            out["positions"] += 1
            out["confirmed"] += state.state is State.STABLE
            fen = tracker.tree[tracker.current].position.full_fen
            good = tracker.sync is Sync.SYNCED and fen == text_of(board)
            out["correct_state" if good else "wrong_state"] += 1
            if not good and len(mistakes) < 20:
                mistakes.append(
                    dict(truth=board.fen(), tracker=fen, sync=tracker.sync.value)
                )
    return dict(**out, games=games, mistakes=mistakes)


def game_pictures(painter) -> list:
    """A drawn game that advances by one move every 0.4 s at 60 pictures/s."""
    base = Scene(size=744, at=(200, 100), canvas=(1920, 1080))
    board, images = chess.Board(), []
    pictures = [painter.draw(replace(base, fen=board.board_fen()))]
    for move in random_line(random.Random(3), 24):
        board.push(move)
        pictures.append(painter.draw(replace(base, fen=board.board_fen())))
    for picture in pictures:
        images += [picture] * 24
    return images


def overhead(load, choice, painter, settings, detection, seconds=6, rounds=4) -> dict:
    """The live window without tracking, with it, and on its page, in turns.

    A drawn game advances by one move every 0.4 seconds, fed from memory at 60
    pictures per second. Physical capture is not included.
    """
    from .panel import TrackingPanel

    images = game_pictures(painter)
    process, runs = psutil.Process(), []
    for turn in range(3 * rounds):
        page = (None, 0, 1)[turn % 3]
        panel = None
        if page is not None:
            panel = TrackingPanel(TrackingService())
            panel.show(page)
            panel.service.submit(lambda t: t.set_fen(chess.STARTING_FEN))
        cpu, start = sum(process.cpu_times()[:2]), perf_counter()
        found = window(
            load, choice, painter, settings, detection, seconds, images, panel
        )
        spent = perf_counter() - start
        row = dict(
            tracking=page is not None,
            page=page,
            recognition_fps=found["fps"]["recognition"],
            display_fps=found["fps"]["display"],
            end_to_end_ms=found["median_ms"].get("active_end_to_end"),
            model_ms=found["median_ms"].get("inference"),
            cpu_cores=round((sum(process.cpu_times()[:2]) - cpu) / spent, 2),
            memory_mib=round(process.memory_info().rss / 2**20),
        )
        if panel:
            stats, snap = panel.service.stats.snapshot(), panel.service.snapshot
            row |= dict(
                moves_found=snap.counts.get("move", 0),
                tracking_ms={
                    k: dict(median=round(v, 3), p95=round(stats["p95_ms"][k], 3))
                    for k, v in stats["median_ms"].items()
                },
                dropped=panel.service.dropped,
            )
            panel.service.close()
        runs.append(row)
    return dict(runs=runs)
