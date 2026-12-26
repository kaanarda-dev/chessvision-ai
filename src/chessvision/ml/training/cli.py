"""Commands for the three controlled Phase 7 experiments."""

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from chessvision.dataset import manifest as io
from chessvision.dataset.cli import resolve
from chessvision.dataset.quality_control import INVALID

from ..core.configuration import load_ml_config

KEYS = ("A", "B", "C")
OVERRIDES = ("device", "epochs", "batch_size", "workers", "seed", "config", "dataset")


def parser():
    p = argparse.ArgumentParser(
        prog="chessvision train",
        description="Train on the verified training split, select on validation.",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--experiment", choices=KEYS, help="Create a run with one")
    mode.add_argument("--all", action="store_true", help="Create a run with A, B, C")
    mode.add_argument("--resume", metavar="RUN_ID", help="Continue unfinished work")
    mode.add_argument("--status", action="store_true", help="Show runs")
    mode.add_argument("--compare", action="store_true", help="Write comparison tables")
    mode.add_argument("--report", action="store_true", help="Write figures and report")
    mode.add_argument(
        "--final-test",
        choices=KEYS,
        help="Measure the selected model once on the reserved test split",
    )
    p.add_argument("--run", metavar="RUN_ID", help="Run to report (default: latest)")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"))
    p.add_argument("--epochs", type=int, help="Also sets the cosine period")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--config", type=Path, help="ML YAML (default: ./ml.yaml)")
    p.add_argument("--dataset", help="Dataset version name or folder")
    p.add_argument("--dataset-root", type=Path, default=io.default_root())
    p.add_argument("--audit", type=Path, help="Phase 5 report folder")
    p.add_argument("--output", type=Path, help="Folder that contains all runs")
    return p


def configure(args):
    cfg = load_ml_config(args.config)
    training, data = cfg.training, cfg.data
    if args.epochs is not None:
        training = replace(training, epochs=args.epochs, t_max=args.epochs)
    if args.batch_size is not None:
        data = replace(data, batch_size=args.batch_size)
    if args.workers is not None:
        data = replace(data, num_workers=args.workers)
    if args.seed is not None:
        cfg = replace(cfg, experiment=replace(cfg.experiment, seed=args.seed))
    if args.device:
        cfg = replace(cfg, device=replace(cfg.device, target=args.device))
    return replace(cfg, training=training, data=data)


def status(root: Path) -> list[dict]:
    from .experiment import EXPERIMENTS, read_status, runs

    result = []
    for run in runs(root):
        info = io.read(run / "run.json")
        states = {}
        for key in info["planned"]:
            value = read_status(run / EXPERIMENTS[key].folder)
            states[key] = f"{value['state']} (epoch {value['epoch']})"
        result.append(dict(run_id=run.name, created=info["created"], **states))
    return result


def execute(args) -> int:
    from .experiment import default_experiments, find_run

    root = (args.output or default_experiments()).resolve()
    if any((p / "complete.json").exists() for p in (root, *root.parents)):
        raise ValueError("Choose an output directory outside all datasets")
    if args.status:
        print(json.dumps(status(root), indent=2))
        return 0
    if args.compare or args.report:
        from .reporting import compare, comparison_table, report

        run = find_run(root, args.run)
        if args.report:
            print(report(run))
        else:
            print(comparison_table(compare(run)["rows"]))
        return 0
    if args.final_test:
        from .final_test import FOLDER, run_final_test

        if not args.run:
            raise ValueError("Name the run explicitly with --run")
        run = find_run(root, args.run)
        result, new = run_final_test(run, args.final_test, args.device or "auto")
        if not new:
            print("Bu çalışmanın test ölçümü daha önce yapıldı, yinelenmedi.")
        scores = result["scores"]
        print(
            f"Test: {scores['samples']} kare, {result['errors']} hata, "
            f"doğruluk {scores['accuracy']:.4f}, makro F1 {scores['macro_f1']:.5f}, "
            f"kayıp {result['loss']:.6f}"
        )
        print(run / FOLDER / "report.md")
        return 0
    from .runner import create_run, run_planned

    if args.resume:
        given = [n for n in OVERRIDES if getattr(args, n) is not None]
        if given:
            raise ValueError(f"A resumed run keeps its settings. Remove: {given}")
        run = find_run(root, args.resume)
    else:
        folder = Path(args.dataset) if args.dataset else None
        folder = folder if folder and folder.is_dir() else None
        dataset = resolve(
            argparse.Namespace(
                path=folder,
                version=None if folder else args.dataset,
                output=args.dataset_root,
            )
        ).resolve()
        keys = KEYS if args.all else (args.experiment,)
        run = create_run(root, dataset, configure(args), keys, args.audit)
    print(f"Çalışma: {run}", flush=True)
    try:
        run_planned(run)
    except KeyboardInterrupt:
        print(f"Devam etmek için: chessvision train --resume {run.name}")
        return 130
    from .reporting import report

    print(f"Rapor: {report(run)}")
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
        print(f"Training error: {exc.name} is missing. See README.md.", file=sys.stderr)
        return 1
    except (*INVALID, RuntimeError) as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        return 1
