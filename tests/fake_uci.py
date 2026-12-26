"""A deterministic UCI engine for tests. Needs no Stockfish.

usage: python fake_uci.py [mode] [note file]. It lists legal moves in the order
of their text and gives each line 10 centipawns less than the one before.
Modes: normal, mute (no uciok), slow (thinks until stop),
patient (the same, but only without a depth limit), deaf (ignores stop),
crash (dies on every go), once (dies on the first go only), illegal, bounds,
mate, silent (bestmove without any line).
"""

import sys
import threading
from pathlib import Path

import chess

mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
note = Path(sys.argv[2]) if len(sys.argv) > 2 else None
board, lines, wdl = chess.Board(), 1, False
halt, worker = threading.Event(), None


def say(text):
    print(text, flush=True)


def line(rank, depth, move, score, more=""):
    tail = " wdl 100 800 100" if wdl else ""
    say(
        f"info depth {depth} seldepth {depth + 2} multipv {rank} score {score}{more}"
        f"{tail} nodes {1000 * depth} nps 50000 hashfull 5 time {depth} pv {move}"
    )


def think(position, words):
    moves = sorted(m.uci() for m in position.legal_moves)[:lines]
    depth = int(words[words.index("depth") + 1]) if "depth" in words else 6
    if mode == "illegal":
        line(1, 1, f"{moves[0]} a1a1", "cp 10")
    elif mode != "silent":
        for d in range(1, min(depth, 6) + 1):
            for rank, move in enumerate(moves, 1):
                if mode == "bounds" and d > 2:
                    line(rank, d, move, "cp 900", " lowerbound")
                elif mode == "mate":
                    line(rank, d, move, f"mate {rank}")
                else:
                    line(rank, d, move, f"cp {50 - 10 * rank}")
    if mode in ("slow", "deaf") or (mode == "patient" and "depth" not in words):
        halt.wait(30)
    say(f"bestmove {moves[0]}")


for raw in sys.stdin:
    words = raw.split()
    if not words:
        continue
    if note and words[0] in ("position", "setoption", "ucinewgame", "go"):
        with note.open("a", encoding="utf-8") as file:
            file.write(raw.strip() + "\n")
    if words[0] == "uci":
        if mode == "mute":
            continue
        say("id name Fake 1.0")
        say("id author tests")
        say("option name Threads type spin default 1 min 1 max 8")
        say("option name Hash type spin default 16 min 1 max 512")
        say("option name MultiPV type spin default 1 min 1 max 4")
        say("option name Skill Level type spin default 20 min 0 max 20")
        say("option name UCI_ShowWDL type check default false")
        say("option name Clear Hash type button")
        say("option name EvalFile type string default fake.nnue")
        say("info string an ordinary remark")
        say("uciok")
    elif words[0] == "isready":
        say("readyok")
    elif words[0] == "setoption":
        if "MultiPV" in words:
            lines = int(words[-1])
        elif "UCI_ShowWDL" in words:
            wdl = words[-1] == "true"
    elif words[0] == "position":
        at = words.index("moves") if "moves" in words else len(words)
        board = chess.Board() if words[1] == "startpos" else chess.Board(
            " ".join(words[2:at])
        )  # fmt: skip
        for move in words[at + 1 :]:
            board.push_uci(move)
    elif words[0] == "go":
        first = note is not None and not note.with_suffix(".died").exists()
        if mode == "crash" or (mode == "once" and first):
            if note:
                note.with_suffix(".died").touch()
            sys.exit(3)
        halt.clear()
        worker = threading.Thread(target=think, args=(board.copy(), words), daemon=True)
        worker.start()
    elif words[0] == "stop":
        if mode != "deaf":
            halt.set()
    elif words[0] == "quit":
        break
