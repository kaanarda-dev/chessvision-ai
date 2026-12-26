"""Phase 6 commands. Reports are written outside datasets and synced folders."""

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from chessvision.dataset import manifest as io
from chessvision.dataset.cli import resolve
from chessvision.dataset.quality_control import INVALID

from .core.configuration import load_ml_config

ACTIONS = {
    "info": "Architecture and configuration overview",
    "summary": "Per-layer shapes, parameters and MACs",
    "check-device": "Verify CUDA with a real computation",
    "forward-test": "Validate outputs and compare devices",
    "gradient-check": "Inspect one backward pass and AdamW step",
    "sanity-check": "Memorize a tiny training subset with a temporary model",
    "benchmark": "Time inference and training steps",
    "benchmark-loader": "Time DataLoader configurations",
    "visualize": "Write educational images",
    "inspect": "Open the Model Inspector window",
}


def _numbers(text):
    try:
        return tuple(int(n) for n in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected integers like 16,32") from exc


def parser():
    p = argparse.ArgumentParser(prog="chessvision model")
    sub = p.add_subparsers(dest="action", required=True)
    for action, text in ACTIONS.items():
        c = sub.add_parser(action, help=text, description=text)
        c.add_argument("--config", type=Path, help="ML YAML (default: ./ml.yaml)")
        c.add_argument("--device", choices=("auto", "cuda", "cpu"))
        c.add_argument("--seed", type=int)
        c.add_argument("--dataset", help="Dataset version name or folder")
        c.add_argument("--dataset-root", type=Path, default=io.default_root())
        c.add_argument("--audit", type=Path, help="Phase 5 report folder")
        c.add_argument("--output", type=Path, help="Report folder")
        many = action in ("forward-test", "benchmark", "benchmark-loader")
        c.add_argument(
            "--batch-size",
            type=_numbers if many else int,
            help="Comma separated list" if many else None,
        )
        many = action == "benchmark-loader"
        c.add_argument("--workers", type=_numbers if many else int)
        c.add_argument("--json", action="store_true", help="Print the full report")
        if action == "forward-test":
            c.add_argument("--synthetic-only", action="store_true")
        if action == "sanity-check":
            c.add_argument("--per-class", type=int, default=3)
        if action in ("sanity-check", "visualize"):
            c.add_argument("--steps", type=int, default=120)
        if action == "benchmark":
            c.add_argument("--amp", action="store_true")
            c.add_argument("--budget", type=float, default=1.0)
            c.add_argument("--end-to-end", action="store_true")
        if action in ("benchmark", "benchmark-loader"):
            c.add_argument("--cache-mib", type=int)
        if action == "benchmark-loader":
            c.add_argument("--samples", type=int, default=768)
            c.add_argument("--prefetch", type=int, default=2)
            c.add_argument("--no-persistent", action="store_true")
            c.add_argument("--no-pin", action="store_true")
        if action == "inspect":
            c.add_argument("--weights", choices=("random", "sanity"), default="random")
    return p


def configure(args):
    cfg = load_ml_config(args.config)
    experiment, device, data = cfg.experiment, cfg.device, cfg.data
    if args.seed is not None:
        experiment = replace(experiment, seed=args.seed)
    if args.device:
        device = replace(device, target=args.device)
    if type(args.batch_size) is int:
        data = replace(data, batch_size=args.batch_size)
    if type(args.workers) is int:
        data = replace(data, num_workers=args.workers)
    if getattr(args, "cache_mib", None) is not None:
        data = replace(data, cache_mib=args.cache_mib)
    return replace(cfg, experiment=experiment, device=device, data=data)


def dataset(args):
    named = args.dataset
    folder = Path(named) if named and Path(named).is_dir() else None
    return resolve(
        argparse.Namespace(
            path=folder,
            version=None if folder else named,
            output=args.dataset_root,
        )
    ).resolve()


def destination(args):
    path = (args.output or io.default_root().parent / "model_runs").resolve()
    if any((p / "complete.json").exists() for p in (path, *path.parents)):
        raise ValueError("Choose an output directory outside all datasets")
    return path


def clean_source(args, cfg):
    """Training squares without augmentation, for diagnostics."""
    from .data.torch_dataset import open_split

    return open_split(
        dataset(args),
        augmentation="none",
        seed=cfg.experiment.seed,
        output=args.audit,
    ).source


def run(args):
    """Return (full report, short report)."""
    from .core.device import environment, select_device, verify_cuda
    from .models.registry import build_model
    from .models.summary import expected_parameters, format_summary, summarize

    cfg = configure(args)
    seed = cfg.experiment.seed
    action = args.action
    if action in ("info", "summary"):
        size = 1 if action == "info" else args.batch_size or 1
        info = summarize(build_model(cfg.model, seed), size)
        info["expected_parameters"] = expected_parameters(cfg.model)
        if info["parameters"] != info["expected_parameters"]:
            raise ValueError("Parameter count differs from the closed-form result")
        if action == "summary":
            return info, format_summary(info)
        keys = ("model", "parameters", "trainable", "parameter_bytes")
        info = {k: info[k] for k in (*keys, "macs_per_image", "conventions")}
        info.update(weights="random initialization, untrained", config=cfg.to_dict())
        return info, info
    if action == "check-device":
        check = verify_cuda()
        report = dict(environment(), computation=check)
        chosen = select_device(cfg.device.target)
        report["selected"] = str(chosen.device)
        report["selection_reason"] = chosen.reason
        return report, report
    device = select_device(cfg.device.target).device
    if action == "forward-test":
        from .diagnostics.architecture import SIZES, forward_test

        sizes = args.batch_size or SIZES
        images = None
        if not args.synthetic_only:
            from .data.torch_dataset import stack

            source = clean_source(args, cfg)
            images, _ = stack(source, source.order(0)[: max(sizes)])
        report = forward_test(cfg, device, images, sizes)
        return report, report
    if action == "gradient-check":
        from .data.torch_dataset import balanced_indices, stack
        from .diagnostics.gradients import gradient_check

        source = clean_source(args, cfg)
        images, labels = stack(source, balanced_indices(source, 2, seed))
        report = gradient_check(cfg, device, images, labels)
        return report, {k: v for k, v in report.items() if k != "parameters"}
    if action == "sanity-check":
        from .diagnostics.gradients import overfit

        source = clean_source(args, cfg)
        report, _ = overfit(
            cfg, device, source, per_class=args.per_class, steps=args.steps
        )
        hidden = ("history", "sample_ids")
        return report, {k: v for k, v in report.items() if k not in hidden}
    if action == "benchmark":
        from .diagnostics.benchmark import SIZES, benchmark_end_to_end, benchmark_model

        if args.end_to_end:
            sizes = args.batch_size or (cfg.data.batch_size,)
            root = dataset(args)
            rows = []
            for size in sizes:
                part = replace(cfg, data=replace(cfg.data, batch_size=size))
                rows.append(benchmark_end_to_end(root, part, device, output=args.audit))
            return dict(rows=rows), dict(rows=rows)
        report = benchmark_model(
            cfg,
            device,
            args.batch_size or SIZES,
            amp=args.amp or cfg.device.mixed_precision and device.type == "cuda",
            budget=args.budget,
        )
        return report, report
    if action == "benchmark-loader":
        from .diagnostics.benchmark import benchmark_loader

        rows = benchmark_loader(
            dataset(args),
            cfg,
            device,
            workers=args.workers or (0, 2, 4, 6),
            sizes=args.batch_size or (16, 32, 64, 128),
            samples=args.samples,
            cache_mib=cfg.data.cache_mib,
            persistent=not args.no_persistent,
            prefetch=args.prefetch,
            pin_memory=False if args.no_pin else cfg.data.pin_memory,
            output=args.audit,
        )
        report = dict(augmentation=cfg.data.augmentation, rows=rows)
        return report, report
    source = clean_source(args, cfg)
    if action == "inspect":
        from .diagnostics.inspector import inspect

        inspect(source, cfg, device, args.weights)
        return None, None
    report = visualize(cfg, device, source, destination(args) / "images", args.steps)
    return report, report


def visualize(cfg, device, source, folder, steps):
    import torch

    from .data.torch_dataset import balanced_indices, stack
    from .diagnostics import visualization as v
    from .diagnostics.gradients import gradient_check, overfit
    from .models.registry import build_model
    from .models.summary import summarize

    seed = cfg.experiment.seed
    model = build_model(cfg.model, seed).to(device).eval()
    index = next(
        (i for i, r in enumerate(source.rows) if r["class_name"] == "white_knight"), 0
    )
    rgb = source.load(index)
    tensor = torch.from_numpy(source.norm.apply(rgb))
    report, fitted = overfit(cfg, device, source, steps=steps)
    images, labels = stack(source, balanced_indices(source, 2, seed))
    cards = dict(
        architecture=v.architecture_card(summarize(model)),
        convolution=v.convolution_card(rgb),
        relu=v.relu_card(),
        max_pooling=v.pooling_card(),
        gradient_norms=v.gradient_card(gradient_check(cfg, device, images, labels)),
        sanity_curves=v.learning_card(report),
    )
    for name, net, note in (
        ("random", model, v.RANDOM),
        ("sanity", fitted, v.SANITY),
    ):
        features, _, _ = v.activations(net, tensor)
        cards[f"kernels_{name}"] = v.kernel_card(net, note)
        for block in v.BLOCKS:
            cards[f"{block}_{name}"] = v.feature_card(features[block], block, note)
    for name, card in cards.items():
        io.save_image(folder / f"{name}.png", card)
    return dict(folder=str(folder), images=sorted(cards), sample=source.rows[index])


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        report, short = run(args)
        if report is None:
            return 0
        path = destination(args) / f"{args.action}.json"
        io.write(path, report)
        shown = report if args.json else short
        text = shown if isinstance(shown, str) else json.dumps(shown, indent=2)
        print(text)
        print(f"Report: {path}", file=sys.stderr)
        return 0 if report.get("passed", True) else 1
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        print("Model error: PyTorch is missing. See README.md.", file=sys.stderr)
        return 1
    except (*INVALID, RuntimeError) as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 1
