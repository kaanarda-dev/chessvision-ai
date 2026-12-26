"""python -m chessvision track"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from chessvision.dataset.manifest import default_root


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chessvision track",
        description="Inspect and measure game tracking without screen capture.",
        epilog="Live tracking is part of: python -m chessvision live",
    )
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("inspect", help="Play readings step by step in a window")
    source = one.add_mutually_exclusive_group()
    source.add_argument("--pgn", type=Path, help="Every position of a finished game")
    source.add_argument("--session", type=Path, help="A saved session.json")
    source.add_argument("--demo", help="One built-in story by name. Default: all")
    one.add_argument("--json", action="store_true", help="Print instead of a window")
    two = sub.add_parser("evaluate", help="Measure and store a local report")
    two.add_argument("kind", choices=("stress", "drawn", "overhead", "overlays"))
    two.add_argument("--games", type=int)
    two.add_argument("--seed", type=int)
    two.add_argument("--backend", choices=("specialist", "template"))
    sub.add_parser("sessions", help="List the saved sessions")
    return p


def _stories(args):
    from .inspector import demos, from_pgn, from_session

    if args.pgn:
        return from_pgn(args.pgn.read_text(encoding="utf-8-sig"))
    if args.session:
        return from_session(args.session)
    found = demos()
    if args.demo:
        chosen = [s for s in found if s.name == args.demo]
        if not chosen:
            names = ", ".join(s.name for s in found)
            raise ValueError(f"No such story. Choose from: {names}")
        return chosen
    return found


def _evaluate(args) -> dict:
    from .stress import stress

    extra = {
        k: v for k, v in dict(games=args.games, seed=args.seed).items() if v is not None
    }
    if any(v < 0 for v in extra.values()) or extra.get("games") == 0:
        raise ValueError("--games and --seed must be positive")
    if args.kind == "stress":
        return stress(**extra)
    from chessvision.detection.models import DetectionConfig
    from chessvision.live.inference_engine import load_engine
    from chessvision.live.models import load_settings
    from chessvision.live.scenes import Painter
    from chessvision.specialist.store import Store

    from .evaluation import drawn, overhead, overlays

    settings, detection = load_settings(), DetectionConfig()
    painter = Painter.from_theme(Store())
    backend = args.backend or settings.backend
    device = "cpu" if backend == "template" else settings.device
    if args.kind == "overhead":
        result = overhead(load_engine, (backend, device), painter, settings, detection)
    else:
        engine = load_engine(backend, device)
        try:
            measure = overlays if args.kind == "overlays" else drawn
            result = measure(engine, painter, settings, detection, **extra)
        finally:
            engine.close()
    return dict(
        source="drawn boards, no physical capture", backend=backend, result=result
    )


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "sessions":
            from .session import saved, summary

            for path in saved():
                print(f"{summary(path)}   {path}")
        elif args.command == "inspect":
            from .inspector import InspectorApp, report

            stories = _stories(args)
            if args.json:
                print(json.dumps([report(s) for s in stories], indent=2))
            else:
                InspectorApp(stories).run()
        else:
            found = _evaluate(args)
            folder = default_root().parent / "specialist" / "tracking_reports"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = folder / f"{args.kind}_{stamp}.json"
            text = json.dumps(found, indent=2)
            path.write_text(text, encoding="utf-8")
            print(text)
            print(path, file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"ChessVision: {exc}", file=sys.stderr)
        return 1
