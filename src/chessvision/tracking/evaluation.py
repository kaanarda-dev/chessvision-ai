"""Offline measurements with drawn boards: whole chain and cost in the window."""

import random
from collections import Counter
from dataclasses import replace
from math import cos, pi, sin
from time import perf_counter

import chess
import psutil

from chessvision.live.evaluation import window
from chessvision.live.models import Frame, State
from chessvision.live.recognizer import Recognizer
from chessvision.live.scenes import Badge, Scene

from .board_converter import to_placement
from .events import Observation
from .fen_manager import text_of
from .service import TrackingService, partial_of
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


RED, GREEN = (60, 50, 215), (90, 170, 70)
CORNERS = (((1, 0), 0.16), ((1, 0), 0.2), ((1, 0), 0.25), ((0.82, 0.18), 0.2),
           ((0.82, 0.18), 0.16), ((0.85, 0.85), 0.2), ((0, 0), 0.2))  # fmt: skip


def _mate(rng) -> tuple[chess.Board, chess.Move]:
    """Position before a mating move from random play."""
    while True:
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 120:
            moves = list(board.legal_moves)
            for move in moves:
                board.push(move)
                mate = board.is_checkmate()
                board.pop()
                if mate:
                    return board, move
            board.push(rng.choice(moves))


def _corner(square: int, side: str) -> tuple[int, int]:
    col, row = chess.square_file(square), 7 - chess.square_rank(square)
    return (col, row) if side == "white" else (7 - col, 7 - row)


def _rest(engine, painter, settings, detection, scene, before) -> tuple[str, str]:
    """One still picture after a known position: how it was read, and the move."""
    recognizer = Recognizer(engine, settings, detection, scene.orientation)
    image, tracker = painter.draw(scene), Tracker()
    tracker.set_fen(before.fen(en_passant="legal"))
    how = "nothing"
    for i in range(12):
        state = recognizer.process(Frame(image, i, i / 10))
        if state.confirmed is not None:
            how = "confirmed"
    if how == "confirmed":
        placement = to_placement(state.raw, scene.orientation)
        tracker.observe(Observation(99, 99.0, placement))
    elif state.evidence is not None and state.evidence.steady:
        how = "doubtful"
        tracker.assist(partial_of(state, 99.0))
    record = tracker.tree[tracker.current].record
    return how, record.uci if record else ""


def overlays(engine, painter, settings, detection, games=40, seed=2026) -> dict:
    """Random mates below badges, and pieces held near a legal target.

    The first part counts missed and wrong moves, the second must accept none.
    """
    rng = random.Random(seed)
    mates, held, wrong = Counter(), Counter(), []
    for _ in range(games):
        before, move = _mate(rng)
        after, side = before.copy(), rng.choice(("white", "black"))
        after.push(move)
        size = rng.choice((480, 520, 600, 640, 744))
        base = Scene(size=size, at=(80, 60), canvas=(1100, 900), orientation=side)
        (dx, dy), radius = rng.choice(CORNERS)
        badges = []
        for color, look in ((after.turn, RED), (not after.turn, GREEN)):
            col, row = _corner(after.king(color), side)
            x, y = min(col + dx, 8 - radius), max(row + dy, radius)
            badges.append(Badge(x, y, radius, look, "disc" if look == RED else "crown"))
        marked = chess.square_name(move.from_square), chess.square_name(move.to_square)
        scene = replace(
            base, fen=after.board_fen(), marked=marked, badges=tuple(badges)
        )
        how, found = _rest(engine, painter, settings, detection, scene, before)
        good = {move.uci(): "right", "": "missed"}.get(found, "wrong")
        mates[f"{how}, {good}"] += 1
        if good == "wrong":
            wrong.append((before.fen(), move.uci(), found))

        other = rng.choice(list(before.legal_moves))
        piece, lifted = before.piece_at(other.from_square), before.copy()
        lifted.remove_piece_at(other.from_square)
        col, row = _corner(other.to_square, side)
        angle, far = 2 * pi * rng.random(), rng.uniform(0.1, 0.7)
        x = min(7.0, max(0.0, col + far * cos(angle)))
        y = min(7.0, max(0.0, row + far * sin(angle)))
        if max(abs(x - col), abs(y - row)) < 0.08:
            continue  # Pushed back onto the square by the edge of the board.
        name = ("white_" if piece.color else "black_") + chess.piece_name(
            piece.piece_type
        )
        kings = [_corner(before.king(c), side) for c in chess.COLORS]
        scene = replace(
            base,
            fen=lifted.board_fen(),
            hidden=(chess.square_name(other.to_square),),
            floating=((name, x, y),),
            badges=tuple(Badge(c + 0.82, r + 0.18) for c, r in kings),
        )
        how, found = _rest(engine, painter, settings, detection, scene, before)
        held[f"{how}, {'accepted' if found else 'nothing accepted'}"] += 1
        if found:
            wrong.append((before.fen(), f"held {other.uci()}", found))
    return dict(mates=dict(mates), held=dict(held), wrong=wrong, seed=seed)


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
