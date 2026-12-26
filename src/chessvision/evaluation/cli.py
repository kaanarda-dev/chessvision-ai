"""Commands for the Phase 8.2 domain shift evaluation."""

import argparse
import json
import logging
import sys
from pathlib import Path

from chessvision.dataset import manifest as io
from chessvision.dataset.quality_control import INVALID

from . import generation


def parser():
    p = argparse.ArgumentParser(
        prog="chessvision evaluate",
        description="Measure trained models on original unseen artwork.",
    )
    topics = p.add_subparsers(dest="topic", required=True)
    s = topics.add_parser("styles", help="Unseen piece styles and board themes")
    mode = s.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true", help="Render and freeze")
    mode.add_argument("--validate", action="store_true", help="Check a frozen dataset")
    mode.add_argument("--run", action="store_true", help="Run all models and domains")
    mode.add_argument("--compare", action="store_true", help="Write comparison tables")
    mode.add_argument("--report", action="store_true", help="Write figures and report")
    mode.add_argument("--inspect", action="store_true", help="Open the inspector")
    s.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    s.add_argument("--batch-size", type=int, default=512)
    s.add_argument("--seed", type=int, default=generation.SEED)
    s.add_argument("--dataset", help="Evaluation dataset name or folder")
    s.add_argument("--checkpoint", help="Phase 7 run name, run folder or best.pt")
    s.add_argument("--output", type=Path, help="Folder for datasets and results")
    s.add_argument(
        "--positions",
        type=int,
        default=generation.POSITIONS,
        help="Source positions, a multiple of four (default: 200)",
    )
    return p


def earlier_datasets() -> list[Path]:
    """Every generated dataset whose positions must not appear again."""
    return sorted(
        p.parent.parent for p in io.default_root().glob("*/manifests/sources.jsonl")
    )


def choose(output: Path, value: str | None) -> Path:
    if value:
        for path in (Path(value), output / "datasets" / value):
            if (path / "frozen.json").is_file():
                return path.resolve()
        raise ValueError(f"Unknown evaluation dataset: {value}")
    found = generation.datasets(output)
    if not found:
        raise ValueError("No evaluation dataset. Use --generate first")
    return found[-1]


def execute(args) -> int:
    output = (args.output or generation.default_evaluations()).resolve()
    if any(
        (p / name).exists()
        for p in (output, *output.parents)
        for name in ("complete.json", "frozen.json")
    ):
        raise ValueError("Choose an output directory outside all datasets")
    if args.generate:
        if args.seed < 0:
            raise ValueError("Seed must be nonnegative")
        root = generation.build(output, args.seed, args.positions, earlier_datasets())
        print(json.dumps(io.read(root / "reports/summary.json"), indent=2))
        from .reporting import design_galleries

        design_galleries(output / "galleries" / root.name)
        print(root)
        return 0
    dataset = choose(output, args.dataset)
    if args.validate:
        print(json.dumps(generation.validate(dataset, earlier_datasets()), indent=2))
        return 0
    from chessvision.ml.generalization import locate
    from chessvision.ml.training.experiment import default_experiments

    from .runner import result_folder, run

    training, keys = locate(args.checkpoint, default_experiments())
    if args.run:
        folder, new = run(
            dataset,
            training,
            keys,
            output,
            device=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        if not new:
            print("Bu ölçüm daha önce tamamlandı, yinelenmedi.")
        print(folder)
        return 0
    folder = result_folder(output, dataset, training, keys)
    if args.compare:
        from .reporting import comparison_table, write_comparison

        write_comparison(folder)
        print(comparison_table(folder))
    elif args.report:
        from .reporting import report

        print(report(folder))
    else:
        from .inspector import inspect

        inspect(folder)
    return 0


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    for stream in (sys.stdout, sys.stderr):
        # Redirected Windows output may use a code page without Turkish letters.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        return execute(args)
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as exc:
        if exc.name not in ("torch", "matplotlib"):
            raise
        print(f"Evaluation error: {exc.name} is missing. See README.", file=sys.stderr)
        return 1
    except (*INVALID, RuntimeError) as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return 1
