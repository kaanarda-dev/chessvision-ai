"""ChessVision command-line entry point."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
from mss.exception import ScreenShotError

from . import __version__
from .capture.monitor_manager import enable_dpi_awareness, list_monitors
from .capture.screen_capture import CaptureError, ScreenCapture
from .core.config import load_config
from .core.logger import configure_logging
from .core.performance import benchmark
from .detection.board_detector import BoardDetector
from .detection.evaluation import evaluate, generate_samples
from .grid import GridExtractor
from .grid.exporter import export_grid, metadata
from .grid.grid_validator import validate_grid
from .grid_evaluation import benchmark_grid, evaluate_grid
from .visualization.preview import Preview


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chessvision",
        description="Open a local preview in ready mode. Press SPACE to capture.",
        epilog="Offline: python -m chessvision "
        "{dataset,augment,model,train,evaluate,specialist,live,track,engine} --help",
    )
    modes = p.add_mutually_exclusive_group()
    p.add_argument(
        "--grid", action="store_true", help="Show 8x8 grid after manual capture start"
    )
    p.add_argument(
        "--orientation",
        choices=("white", "black"),
        help="Manually choose which side is at the bottom",
    )
    p.add_argument(
        "--board-only",
        action="store_true",
        help="Treat the entire supplied image as a pre-cropped board",
    )
    modes.add_argument(
        "--extract-grid",
        type=Path,
        metavar="FILE",
        help="Extract and validate a local image grid, print JSON",
    )
    modes.add_argument(
        "--export-squares",
        type=Path,
        metavar="FILE",
        help="Explicitly export a local image's grid and metadata",
    )
    modes.add_argument(
        "--benchmark-grid",
        action="store_true",
        help="Time grid operations on generated board arrays",
    )
    modes.add_argument(
        "--evaluate-grid",
        action="store_true",
        help="Measure square accuracy on fresh synthetic scenes",
    )
    modes.add_argument(
        "--detect-image",
        type=Path,
        metavar="FILE",
        help="Detect a board in a local image and print JSON",
    )
    modes.add_argument(
        "--generate-samples",
        type=int,
        metavar="N",
        help="Write N synthetic scenes and ground truth",
    )
    modes.add_argument(
        "--evaluate-detection",
        action="store_true",
        help="Evaluate on 300 positive and 150 negative held-out scenes",
    )
    modes.add_argument(
        "--benchmark-detection",
        action="store_true",
        help="Time detection on a smaller synthetic development set",
    )
    p.add_argument(
        "--detect-board",
        action="store_true",
        help="Enable detection after manual capture start",
    )
    p.add_argument(
        "--detection-debug",
        action="store_true",
        help="Enable detection and diagnostic overlays in preview",
    )
    modes.add_argument(
        "--list-monitors",
        action="store_true",
        help="List physical display bounds without capturing pixels",
    )
    modes.add_argument(
        "--benchmark",
        metavar="SECONDS",
        type=int,
        help="Explicitly start headless screen capture for 1-3600 s",
    )
    p.add_argument("--monitor", type=int, help="One-based monitor index")
    p.add_argument("--fps", type=int, help="Target frames per second (1-1000)")
    p.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="YAML path (default: ./config.yaml)",
    )
    p.add_argument("--grayscale", action="store_true", help="Show a grayscale preview")
    p.add_argument("--no-hud", action="store_true", help="Hide performance overlay")
    p.add_argument("--version", action="version", version=__version__)
    return p


def main(argv: list[str] | None = None) -> int:
    """Validate options before opening a window or starting a benchmark."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["augment"]:
        from .augmentation.cli import main as augment_main

        return augment_main(argv[1:])
    if argv[:1] == ["evaluate"]:
        from .evaluation.cli import main as evaluate_main

        return evaluate_main(argv[1:])
    if argv[:1] == ["train"]:
        from .ml.training.cli import main as train_main

        return train_main(argv[1:])
    if argv[:1] == ["model"]:
        from .ml.cli import main as model_main

        return model_main(argv[1:])
    if argv[:1] == ["specialist"]:
        from .specialist.cli import main as specialist_main

        return specialist_main(argv[1:])
    if argv[:1] == ["live"]:
        from .live.cli import main as live_main

        return live_main(argv[1:])
    if argv[:1] == ["track"]:
        from .tracking.cli import main as track_main

        return track_main(argv[1:])
    if argv[:1] == ["engine"]:
        from .engine.cli import main as engine_main

        return engine_main(argv[1:])
    if argv[:1] == ["dataset"]:
        from .dataset.cli import main as dataset_main

        return dataset_main(argv[1:])
    args = parser().parse_args(argv)
    try:
        enable_dpi_awareness()
        if args.list_monitors:
            displays = list_monitors()
            if not displays:
                raise CaptureError("No monitors detected")
            for display in displays:
                print(display)
            return 0
        config = load_config(args.config, monitor=args.monitor, fps=args.fps)
        grid = replace(
            config.grid,
            enabled=config.grid.enabled or args.grid,
            orientation=args.orientation or config.grid.orientation,
        )
        path = args.detect_image or args.extract_grid or args.export_squares
        if args.board_only and not (args.extract_grid or args.export_squares):
            raise ValueError("--board-only requires --extract-grid or --export-squares")
        configure_logging(config.level, config.root / "logs")
        if args.benchmark_grid:
            print(json.dumps(benchmark_grid(grid), indent=2))
        elif args.evaluate_grid:
            print(
                json.dumps(evaluate_grid(config.root, grid, config.detection), indent=2)
            )
        elif path:
            data = np.frombuffer(path.read_bytes(), np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if frame is None:
                raise ValueError(f"Invalid image: {path}")
            result = (
                None
                if args.board_only
                else BoardDetector(config.detection).detect(frame)
            )
            if args.detect_image:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                if result and not result.detected:
                    raise ValueError(f"No board detected: {result.rejection_reason}")
                snapshot = GridExtractor(grid).extract(
                    frame,
                    result.bounding_box if result else None,
                    confidence=result.confidence_score if result else None,
                )
                if args.export_squares:
                    print(export_grid(snapshot, config.root / grid.directory))
                else:
                    validate_grid(snapshot)
                    print(json.dumps(metadata(snapshot), indent=2))
        elif args.generate_samples is not None:
            print(generate_samples(config.root, args.generate_samples))
        elif args.evaluate_detection or args.benchmark_detection:
            report = evaluate(
                config.root,
                config.detection,
                development=args.benchmark_detection,
                positives=30 if args.benchmark_detection else 300,
                negatives=15 if args.benchmark_detection else 150,
            )
            print(json.dumps(report, indent=2))
        elif args.benchmark is not None:
            with ScreenCapture(config.monitor, config.target_fps, config.region) as dev:
                result = benchmark(dev, args.benchmark, config.rolling_window)
                print(json.dumps(asdict(result), indent=2))
        else:
            Preview(
                replace(
                    config,
                    grid=grid,
                    grayscale=config.grayscale or args.grayscale,
                    show_hud=config.show_hud and not args.no_hud,
                    detection=replace(
                        config.detection,
                        enabled=config.detection.enabled
                        or grid.enabled
                        or args.detect_board
                        or args.detection_debug,
                        debug=config.detection.debug or args.detection_debug,
                    ),
                )
            ).run()
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, CaptureError, ScreenShotError, cv2.error) as exc:
        print(f"ChessVision: {exc}", file=sys.stderr)
        return 1
