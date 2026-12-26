"""Offline dataset commands. No capture device or desktop enumeration."""

import argparse
import json
import sys
from pathlib import Path

from . import manifest as io
from .dataset_builder import build, plan_at
from .dataset_inspector import inspect
from .evaluation import evaluate_boards
from .models import PROFILES, RESOLUTIONS, Plan
from .quality_control import INVALID, audit
from .real_import import import_export
from .statistics import reports


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chessvision dataset")
    sub = p.add_subparsers(dest="action", required=True)
    for action in (
        "generate",
        "validate",
        "stats",
        "preview",
        "inspect",
        "check-leakage",
        "evaluate-boards",
        "import-export",
    ):
        command = sub.add_parser(action)
        command.add_argument(
            "--output",
            type=Path,
            default=io.default_root(),
            help="Dataset parent directory",
        )
        if action == "generate":
            command.add_argument("--profile", choices=PROFILES, default="smoke")
            command.add_argument("--seed", type=int, default=42)
            command.add_argument(
                "--strategy", choices=["mixed", "opening", "capture"], default="mixed"
            )
            command.add_argument(
                "--protocol", choices=["grouped", "style"], default="grouped"
            )
            command.add_argument("--max-attempts", type=int)
            command.add_argument(
                "--resolutions", nargs="+", type=int, default=RESOLUTIONS
            )
            command.add_argument(
                "--quota", metavar="CLASS=COUNT", action="append", default=[]
            )
            command.add_argument(
                "--resume", type=Path, help="Unfinished dataset folder"
            )
        elif action == "import-export":
            command.add_argument("folder", type=Path)
            command.add_argument("--fen", required=True)
            command.add_argument(
                "--orientation", required=True, choices=["white", "black"]
            )
        else:
            group = command.add_mutually_exclusive_group()
            group.add_argument("--path", type=Path)
            group.add_argument("--version", help="Version directory name")
            if action == "evaluate-boards":
                command.add_argument("--limit", type=int)
    return p


def resolve(args: argparse.Namespace) -> Path:
    if args.path:
        return args.path
    if args.version:
        if Path(args.version).name != args.version or args.version in (".", ".."):
            raise ValueError("Provide a version directory name only")
        return args.output / args.version
    choices = [
        p
        for p in args.output.glob("chessvision_v1_*")
        if (p / "complete.json").is_file()
    ]
    if not choices:
        raise ValueError("No completed dataset. Specify --path or generate one.")
    return max(choices, key=lambda p: (p / "complete.json").stat().st_mtime_ns)


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    try:
        action = args.action
        if action == "import-export":
            path = import_export(args.folder, args.fen, args.orientation, args.output)
            print(str(path) if path else "Review cancelled")
            return 0
        if action == "generate":
            quotas = {}
            for value in args.quota:
                name, n = value.split("=", 1)
                quotas[name] = int(n)
            plan = (
                plan_at(args.resume)
                if args.resume
                else Plan(
                    args.profile,
                    args.seed,
                    args.protocol,
                    args.strategy,
                    tuple(args.resolutions),
                    quotas,
                    args.max_attempts,
                )
            )
            root = build(args.output, plan, resume=args.resume)
        else:
            root = resolve(args)
        print(f"Dataset: {root}", file=sys.stderr)
        if action in ("generate", "validate", "check-leakage"):
            quality = audit(root)
            if not quality["training_ready"]:
                print(json.dumps(quality, indent=2))
                return 1
            reports(root)
            result = (
                io.read(root / "reports" / "leakage_report.json")
                if action == "check-leakage"
                else quality
            )
        elif action == "inspect":
            inspect(root)
            return 0
        elif action == "evaluate-boards":
            result = evaluate_boards(root, args.limit)
        elif action == "preview":
            reports(root)
            result = dict(
                overview=str(root / "previews" / "contact_sheets" / "overview.png")
            )
        else:
            result = io.read(root / "reports" / "summary.json")
            result["quality"] = io.read(root / "reports" / "quality_report.json")
        print(json.dumps(result, indent=2))
        return 0
    except KeyboardInterrupt:
        print(
            "Stopped. Resume incomplete generation with --resume PATH.", file=sys.stderr
        )
        return 130
    except INVALID as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 1
