"""python -m chessvision engine"""

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import chess

from chessvision.dataset.manifest import default_root

from .analysis_service import AnalysisService
from .engine_config import CUSTOM, PRESETS, load_settings
from .engine_events import EngineState
from .installation import digest, find, install
from .position import from_fen, from_pgn

KINDS = ("threads", "hash", "latency", "live")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chessvision engine",
        description="Analyze positions with a local Stockfish, without any capture.",
        epilog="For analysis boards, training and finished games. "
        "The window: python -m chessvision live --page 6",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Installation, UCI check")
    mode.add_argument("--install", action="store_true", help="Get the pinned release")
    mode.add_argument("--analyze", action="store_true", help="Default with --fen etc.")
    mode.add_argument(
        "--benchmark", nargs="?", const="threads", choices=KINDS, help="Measure here"
    )
    mode.add_argument(
        "--inspect", action="store_true", help="Open the diagnostics page, capture off"
    )
    p.add_argument("--archive", type=Path, help="With --install: a downloaded file")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--fen", help="Complete FEN. Default: the start position")
    source.add_argument("--pgn", type=Path, help="Finished game, its last position")
    p.add_argument("--ply", type=int, help="With --pgn: after this many half moves")
    p.add_argument("--preset", type=str.upper, choices=PRESETS)
    p.add_argument("--depth", type=int)
    p.add_argument("--time", type=int, metavar="MS")
    p.add_argument("--nodes", type=int)
    p.add_argument("--multipv", type=int)
    p.add_argument("--threads", type=int)
    p.add_argument("--hash", type=int, metavar="MIB")
    p.add_argument("--json", action="store_true")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    return p


def _settings(args):
    changes = dict(multipv=args.multipv, threads=args.threads, hash_mb=args.hash)
    changes = {k: v for k, v in changes.items() if v is not None}
    settings = replace(load_settings(args.config), **changes)
    own = dict(depth=args.depth, time_ms=args.time, nodes=args.nodes)
    if any(v is not None for v in own.values()):
        if args.preset not in (None, CUSTOM):
            raise ValueError("Give a preset or own limits, not both")
        settings = replace(settings, custom=own, preset=CUSTOM)
    elif args.preset:
        settings = replace(settings, preset=args.preset)
    return settings


def _position(args):
    if args.ply is not None and args.pgn is None:
        raise ValueError("--ply needs --pgn")
    if args.pgn is None:
        return from_fen(args.fen or chess.STARTING_FEN)
    found, _ = from_pgn(args.pgn.read_text(encoding="utf-8-sig"))
    if args.ply is not None:
        if not 0 <= args.ply <= len(found.moves):
            raise ValueError(f"--ply must be in 0..{len(found.moves)}")
        found = replace(found, moves=found.moves[: args.ply])
    return found


def _status(settings) -> dict:
    found = find(settings.path)
    good = None if found.sha256 is None else digest(found.path) == found.sha256
    service = AnalysisService(settings)
    try:
        service.open()
        status = service.wait(EngineState.READY, EngineState.ERROR, seconds=60)
        if status.state is EngineState.ERROR:
            raise RuntimeError(status.message)
        identity = status.identity
        return dict(
            name=identity.name,
            release=identity.release,
            network=identity.network,
            program_unchanged=good,
            uci="uciok and readyok received",
            threads=status.settings.threads,
            hash_mb=status.settings.hash_mb,
            preset=settings.preset,
            options=identity.options,
        )
    finally:
        service.close()


def _analyze(args, settings) -> None:
    position, limits = _position(args), settings.limits()
    service = AnalysisService(settings)
    try:
        service.request(position, limits)
        status = service.wait(
            EngineState.COMPLETED, EngineState.ERROR, EngineState.NOT_INSTALLED,
            seconds=limits.seconds + 60,
        )  # fmt: skip
        if status.state is not EngineState.COMPLETED:
            raise RuntimeError(status.message)
        result = status.result
    finally:
        service.close()
    if not args.json:
        print(result.report())
        if not position.past_known:
            print("Note: earlier positions are unknown, repetitions can be missed.")
        return
    lines = [
        dict(
            rank=c.rank, san=c.san[0], uci=c.move, evaluation=c.score.text(),
            kind=c.score.kind, white_value=c.score.value, depth=c.depth,
            seldepth=c.seldepth, variation=list(c.uci),
        )
        for c in result.lines
    ]  # fmt: skip
    data = dict(
        fen=position.fen,
        engine=result.engine,
        limits=limits.describe(),
        result=result.ending.text if result.ending else None,
        claims=result.claims,
        nodes=result.nodes,
        nps=result.nps,
        time_ms=result.time_ms,
        lines=lines,
    )
    print(json.dumps(data, indent=2))


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    try:
        settings = _settings(args)
        if args.archive and not args.install:
            raise ValueError("--archive needs --install")
        if args.install:
            found = install(archive=args.archive)
            print(f"{found.release} is installed: {found.path}")
        elif args.status:
            print(json.dumps(_status(settings), indent=2))
        elif args.inspect:
            from chessvision.live.cli import main as live

            return live(["--page", "7", "--config", str(args.config)])
        elif args.benchmark:
            from .benchmark import run

            report = run(args.benchmark, settings)
            folder = default_root().parent / "engines" / "reports"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = folder / f"{args.benchmark}_{stamp}.json"
            text = json.dumps(report, indent=2)
            path.write_text(text, encoding="utf-8")
            print(text)
            print(path, file=sys.stderr)
        elif argv:
            _analyze(args, settings)
        else:
            parser().print_help()
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"ChessVision: {exc}", file=sys.stderr)
        return 1
