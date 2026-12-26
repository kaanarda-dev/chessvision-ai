"""Local Phase 5 commands. All reports live outside source datasets."""

import argparse
import json
import sys
from pathlib import Path

from chessvision.dataset import manifest as io
from chessvision.dataset.cli import resolve
from chessvision.dataset.quality_control import INVALID

from .audit import destination, validate
from .loader import Dataset
from .models import NAMES
from .presets import preset
from .preview import gallery, inspect
from .review import compare
from .statistics import benchmark, evaluate


def parser():
    p = argparse.ArgumentParser(prog="chessvision augment")
    p.add_argument(
        "action",
        choices=("preview", "validate", "compare", "evaluate", "benchmark", "gallery"),
    )
    selector = p.add_mutually_exclusive_group()
    selector.add_argument("--path", type=Path)
    selector.add_argument("--version")
    p.add_argument("--dataset-root", type=Path, default=io.default_root())
    p.add_argument("--output", type=Path)
    p.add_argument("--preset", type=str.lower, choices=NAMES)
    p.add_argument("--config", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--samples", type=int)
    p.add_argument("--views", type=int, default=2)
    return p


def main(argv):
    args = parser().parse_args(argv)
    try:
        if min(args.seed, args.epoch) < 0 or any(
            n is not None and n < 1 for n in (args.samples, args.views, args.batch_size)
        ):
            raise ValueError("Invalid seed, epoch or count")
        root = resolve(
            argparse.Namespace(
                path=args.path, version=args.version, output=args.dataset_root
            )
        ).resolve()
        output = destination(root, args.output)
        print(f"Dataset: {root}\nPhase 5 reports: {output}", file=sys.stderr)
        if args.action == "validate":
            result = validate(root, output)
        elif args.action == "compare":
            result = compare(root, output)
        else:
            cfg = preset(args.preset or "standard", args.config)
            data = Dataset(root, output=output, seed=args.seed, config=cfg)
            if args.action == "preview":
                inspect(data, args.epoch, args.config, args.samples)
                return 0
            if args.action == "evaluate":
                configs = (
                    [cfg]
                    if args.preset
                    else [preset(n, args.config) for n in NAMES[1:]]
                )
                report = evaluate(data, configs, args.epoch, args.views, args.samples)
                result = [r for r in report["groups"] if r["group"] == "all"]
            elif args.action == "benchmark":
                sizes = (args.batch_size,) if args.batch_size else (1, 16, 32, 64, 128)
                result = benchmark(data, args.epoch, args.samples or 1024, sizes)
            else:
                result = dict(tiles=gallery(data, args.epoch, args.config))
        print(json.dumps(result, indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except INVALID as exc:
        print(f"Augmentation error: {exc}", file=sys.stderr)
        return 1
