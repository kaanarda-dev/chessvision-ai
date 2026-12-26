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
        description="Dataset, models and evaluation for one board theme.",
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
    t = topics.add_parser("train", help="Freeze a protocol, train all runs, select")
    t.add_argument("--data", help="Export folder name (default: the newest)")
    t.add_argument("--resume", action="store_true", help="Continue an experiment")
    e = topics.add_parser("evaluate", help="Final measurement of a frozen selection")
    e.add_argument(
        "--final", action="store_true", help="Open the reserved boards. Works once"
    )
    m = topics.add_parser("benchmark", help="Latency on boards outside the test part")
    m.add_argument("--repeats", type=int, default=20)
    g = topics.add_parser("report", help="Local figures and tables")
    v = topics.add_parser("results", help="Browse the stored final predictions")
    for item in (t, e, m, g, v):
        item.add_argument("--run", help="Experiment name (default: the newest)")
    e.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    for item in (r, b, t):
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


def experiments(args, store: Store) -> int:
    """Phase 8.4.2. PyTorch is imported only by the parts that need it."""
    from chessvision.ml.specialist import protocol

    root = store.root / "experiments"
    if args.topic == "train":
        from chessvision.ml.specialist import selection, training

        if args.resume:
            run = protocol.find(root, args.run)
        else:
            if args.run:
                raise ValueError("--run needs --resume. A new experiment gets a name")
            run = new_experiment(args, store, root)
        print(f"Experiment {run.name}", flush=True)
        training.run_all(run)
        found = selection.freeze(run)
        show({k: v for k, v in found.items() if k != "checkpoints"})
        return 0
    run = protocol.find(root, args.run)
    if args.topic == "evaluate":
        from chessvision.ml.specialist import campaign

        if args.final:
            found, new = campaign.measure(run, store.root, device=args.device)
        else:
            found, new = campaign.cached(run), False
        print("Measured now" if new else "Stored result, no board was opened")
        print(result_table(found))
    elif args.topic == "benchmark":
        from chessvision.ml.specialist.benchmark import measure

        show(measure(run, store.root, repeats=args.repeats)["methods"])
    elif args.topic == "report":
        from chessvision.ml.specialist.reporting import report

        print(report(run))
    else:
        from .viewer import inspect

        inspect(run)
    return 0


def new_experiment(args, store: Store, root: Path) -> Path:
    from chessvision.ml.generalization import locate
    from chessvision.ml.specialist import protocol, training
    from chessvision.ml.training.experiment import default_experiments

    folder = store.root / "exports"
    found = sorted(
        folder.glob("*/complete.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if args.data:
        found = [p for p in found if p.parent.name == args.data]
    if not found:
        raise ValueError("No matching export. Run: specialist validate --export")
    general, _ = locate(args.checkpoint, default_experiments())
    return protocol.create(
        root,
        found[0].parent,
        protocol.load_plan(args.config),
        store.settings,
        training.describe_general(general),
        device=args.device,
    )


def result_table(found: dict) -> str:
    lines = [
        f"{'Method':<20}{'Square':>9}{'Occupied':>10}{'Empty':>8}{'F1':>8}"
        f"{'Exact':>8}{'Pipeline':>10}"
    ]
    for name, m in found["methods"].items():
        s, b, a = m["squares"], m["boards"], m["automatic"]
        lines.append(
            f"{name:<20}{s['accuracy']:>9.4f}{s['occupied_accuracy']:>10.4f}"
            f"{s['empty_accuracy']:>8.4f}{s['macro_f1']:>8.4f}"
            f"{b['exact']:>5}/{b['boards']}{a['exact']:>7}/{a['boards']}"
        )
    return "\n".join(lines)


def dispatch(args) -> int:
    store = Store(args.root, load_settings(args.config))
    if args.topic in ("train", "evaluate", "benchmark", "report", "results"):
        return experiments(args, store)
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
