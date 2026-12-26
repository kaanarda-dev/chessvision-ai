"""python -m chessvision specialist {reference,collect,positions,...}"""

import argparse
import json
import sys
from pathlib import Path

import cv2
from mss.exception import ScreenShotError

from chessvision.capture.monitor_manager import enable_dpi_awareness
from chessvision.capture.screen_capture import CaptureError

from .settings import PURPOSES, load_settings
from .store import Store


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chessvision specialist",
        description="Collect a reviewed dataset for one board theme and piece design.",
    )
    p.add_argument("--root", type=Path, help="Collection folder (default: local data)")
    p.add_argument("--config", type=Path, help="Settings (default: ./specialist.yaml)")
    topics = p.add_subparsers(dest="topic", required=True)
    r = topics.add_parser("reference", help="Analyze the reference screenshot")
    r.add_argument("--image", type=Path, help="Another reference file")
    r.add_argument("--diagnose", action="store_true", help="Also run Model C on it")
    c = topics.add_parser("collect", help="Open the Dataset Studio in ready state")
    c.add_argument("--purpose", choices=PURPOSES, default="training")
    c.add_argument("--monitor", type=int, default=1, help="Monitor with the board")
    topics.add_parser("positions", help="Write the collection plan, PGN and guide")
    topics.add_parser("render", help="Draw the remaining training positions")
    topics.add_parser("inspect", help="Browse accepted boards")
    v = topics.add_parser("validate", help="Check every stored file again")
    v.add_argument("--export", action="store_true", help="Then write a 64x64 dataset")
    s = topics.add_parser("stats", help="Progress and missing combinations")
    s.add_argument("--json", action="store_true", help="Complete numbers")
    b = topics.add_parser("baseline", help="Template matching and Model C")
    b.add_argument(
        "--final", action="store_true", help="Open the reserved boards. Do this once"
    )
    for item in (r, b):
        item.add_argument("--checkpoint", help="Phase 7 run name, folder or best.pt")
        item.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return p


def show(data: dict) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def stats_text(s: dict) -> str:
    lines = ["Checklist"]
    for name, v in [*s["targets"].items(), ("final", s["final"])]:
        note = f"   ({v['drawn']} drawn)" if v.get("drawn") else ""
        lines.append(f"  {name:<14}{v['done']:>3} / {v['target']}{note}")
    lines += [
        "",
        f"Real boards {s['boards']}, drawn {s['drawn']}, "
        f"positions {s['positions']}, sessions {s['sessions']}, "
        f"sizes {len(s['sizes'])}, rejected {s['rejected']}",
        f"Squares {s['squares']}, different {s['unique_squares']}",
        "",
        f"{'Class':<14}{'light':>7}{'dark':>7}{'marked':>8}{'unique':>8}",
    ]
    for name, v in s["coverage"].items():
        lines.append(
            f"{name:<14}{v['positions_light']:>7}{v['positions_dark']:>7}"
            f"{v['highlighted']:>8}{s['unique_per_class'][name]:>8}"
        )
    lines += ["", f"Missing ({len(s['missing'])})"]
    lines += [f"  {gap}" for gap in s["missing"]]
    return "\n".join(lines)


def dispatch(args) -> int:
    store = Store(args.root, load_settings(args.config))
    if args.topic == "reference":
        from . import reference

        found = reference.run(store.root, args.image)
        show({k: v for k, v in found.items() if k not in ("squares", "classes")})
        if args.diagnose:
            from .baseline import diagnose

            found = diagnose(store.root, device=args.device, checkpoint=args.checkpoint)
            show({k: v for k, v in found.items() if k not in ("squares", "model")})
    elif args.topic in ("collect", "inspect"):
        from .studio import run

        enable_dpi_awareness()
        if args.topic == "inspect":
            run(store, browse=True)
        else:
            run(store, purpose=args.purpose, monitor=args.monitor)
    elif args.topic == "positions":
        from .positions import write_plan

        show(write_plan(store.root / "manifests" / "plan"))
    elif args.topic == "render":
        from .rendering import render

        show(render(store))
    elif args.topic == "validate":
        found = store.validate()
        show(found)
        if not found["valid"]:
            return 1
        if args.export:
            from .export import export

            show(export(store))
    elif args.topic == "stats":
        from .coverage import progress

        found = progress(store)
        show(found) if args.json else print(stats_text(found))
    else:
        from .baseline import compare

        show(
            compare(
                store,
                final=args.final,
                device=args.device,
                checkpoint=args.checkpoint,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A redirected Windows console may not know every Turkish letter.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parser().parse_args(argv)
    try:
        return dispatch(args)
    except KeyboardInterrupt:
        return 130
    except ImportError as exc:
        print(f"ChessVision: missing optional package, {exc}", file=sys.stderr)
        return 1
    except (
        ValueError,
        RuntimeError,
        OSError,
        CaptureError,
        ScreenShotError,
        cv2.error,
    ) as exc:
        print(f"ChessVision: {exc}", file=sys.stderr)
        return 1
