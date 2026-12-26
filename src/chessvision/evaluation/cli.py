"""Commands for the Phase 8.2 and 8.3 evaluations."""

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
        description="Measure trained models on unseen artwork and real screenshots.",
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
    real_options(topics.add_parser("real", help="User-supplied real screenshots"))
    return p


def real_options(r) -> None:
    mode = r.add_mutually_exclusive_group(required=True)
    mode.add_argument("--import", dest="load", action="store_true", help="Unpack")
    mode.add_argument("--annotate", action="store_true", help="Open the editor")
    mode.add_argument("--validate", action="store_true", help="Check and freeze")
    mode.add_argument("--run", action="store_true", help="Measure all models")
    mode.add_argument("--compare", action="store_true", help="Write tables")
    mode.add_argument("--report", action="store_true", help="Write figures and report")
    mode.add_argument("--benchmark", action="store_true", help="Measure latency")
    mode.add_argument("--inspect", action="store_true", help="Open the inspector")
    r.add_argument("--archives", type=Path, help="Folder with the ZIP archives")
    r.add_argument("--dataset", help="Imported dataset name or folder")
    r.add_argument("--checkpoint", help="Phase 7 run name, run folder or best.pt")
    r.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    r.add_argument("--batch-size", type=int, default=512)
    r.add_argument("--output", type=Path, help="Folder for datasets and results")
    r.add_argument("--reviewer", default="owner", help="Name stored by --annotate")
    r.add_argument("--model", default="C", help="Model used by --benchmark")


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


def real(args) -> int:
    """Phase 8.3. Screenshots and every picture made from them stay local."""
    from .real import annotation, importer

    output = (args.output or importer.default_real()).resolve()
    if args.load:
        root, missing = importer.import_archives(
            args.archives or importer.default_external(), output
        )
        for name in missing:
            print(f"Missing archive: {name}", file=sys.stderr)
        if not (root / "annotations.json").is_file():
            annotation.propose(root)
        print(root)
        return 0
    root = importer.latest(output, args.dataset)
    if args.annotate:
        from .real.editor import edit

        edit(root, args.reviewer)
        return 0
    if args.validate:
        print(json.dumps(annotation.validate(root), indent=2, ensure_ascii=False))
        return 0
    from chessvision.ml.generalization import locate
    from chessvision.ml.training.experiment import default_experiments

    from .real import pipeline

    training, keys = locate(args.checkpoint, default_experiments())
    if args.run:
        folder, new = pipeline.run(
            root,
            training,
            keys,
            output,
            device=args.device,
            batch_size=args.batch_size,
        )
        if not new:
            print("Bu ölçüm daha önce tamamlandı, yinelenmedi.")
        print(folder)
        return 0
    folder = pipeline.result_folder(output, root, training, keys)
    if not (folder / "complete.json").is_file():
        raise ValueError(f"No completed evaluation in {folder}")
    if args.benchmark:
        from .real.performance import measure

        if args.model not in keys:
            raise ValueError(f"Unknown model: {args.model}")
        result = measure(folder, args.model, device=args.device, run=training)
        print(json.dumps(result, indent=2))
    elif args.compare:
        from .real.reporting import comparison_table, write_comparison

        write_comparison(folder)
        print(comparison_table(folder))
    elif args.report:
        from .real.reporting import report

        print(report(folder))
    else:
        from .real.inspector import inspect

        inspect(folder)
    return 0


def execute(args) -> int:
    if args.topic == "real":
        return real(args)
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
