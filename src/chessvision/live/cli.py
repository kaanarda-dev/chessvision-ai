"""python -m chessvision live"""

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .models import BACKENDS, load_settings

KINDS = ("robustness", "transitions", "benchmark")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chessvision live",
        description="Open the live recognition window. Capture starts with SPACE.",
        epilog="Recognition never suggests a move. Engine analysis is a separate page, "
        "off until you start it, for analysis boards and finished games.",
    )
    p.add_argument("--device", choices=("cuda", "cpu"), help="Default: CUDA if usable")
    p.add_argument("--backend", choices=BACKENDS)
    p.add_argument("--orientation", choices=("white", "black"), default="white")
    p.add_argument("--monitor", type=int, help="One-based index. Default: primary")
    p.add_argument("--fps", type=int, help="Target capture rate")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--debug", action="store_true", help="Show every overlay")
    p.add_argument("--experiment", help="Run name, if there are several")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay",
        type=Path,
        metavar="PATH",
        help="Read an image, a folder or a video instead of the screen, print JSON",
    )
    mode.add_argument(
        "--evaluate",
        choices=KINDS,
        help="Measure on drawn boards and store a local report",
    )
    mode.add_argument(
        "--diagnose",
        type=Path,
        metavar="FOLDER",
        help="Repeat a failure saved with S, print the reasons as JSON",
    )
    p.add_argument(
        "--no-tracking", action="store_true", help="Recognition only, without a game"
    )
    p.add_argument(
        "--page",
        type=int,
        choices=range(1, 8),
        default=1,
        help="First page, 2: game, 6: engine analysis",
    )
    p.add_argument("--window", action="store_true", help="With --replay: show it")
    return p


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    try:
        return _run(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"ChessVision: {exc}", file=sys.stderr)
        return 1


def _settings(args):
    settings = load_settings(args.config)
    changes = dict(
        backend=args.backend, device=args.device, monitor=args.monitor, fps=args.fps
    )
    return replace(settings, **{k: v for k, v in changes.items() if v is not None})


def _detection(path: Path):
    from chessvision.core.config import load_config
    from chessvision.detection.models import DetectionConfig

    return load_config(path).detection if path.is_file() else DetectionConfig()


def _run(args) -> int:
    from chessvision.capture.monitor_manager import enable_dpi_awareness, list_monitors
    from chessvision.core.logger import configure_logging
    from chessvision.dataset.manifest import default_root

    from .inference_engine import load_engine
    from .replay import ReplaySource, pictures, run

    if args.window and not args.replay:
        raise ValueError("--window needs --replay")
    if args.replay and not args.replay.exists():
        raise ValueError(f"Not found: {args.replay}")
    settings, detection = _settings(args), _detection(args.config)

    def load(backend, device):
        return load_engine(backend, device, run=args.experiment)

    if args.diagnose:
        from chessvision.tracking.diagnosis import repeat
        from chessvision.tracking.settings import load_settings as rules

        engine = load(settings.backend, settings.device)
        try:
            report = repeat(
                args.diagnose, engine, settings, detection, rules(args.config)
            )
        finally:
            engine.close()
        print(json.dumps(report, indent=2))
        return 0
    home = default_root().parent
    if args.evaluate:
        from .evaluation import evaluate

        report = evaluate(args.evaluate, settings, detection, load)
        folder = home / "specialist" / "live_reports"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = folder / f"{args.evaluate}_{stamp}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(path, file=sys.stderr)
        return 0
    if args.replay and not args.window:
        from .recognizer import Recognizer

        engine = load(settings.backend, settings.device)
        try:
            recognizer = Recognizer(engine, settings, detection, args.orientation)
            report = run(recognizer, pictures(args.replay), settings.fps)
        finally:
            engine.close()
        print(json.dumps(report, indent=2))
        return 0
    from .app import LiveApp
    from .controller import Controller

    configure_logging("INFO", home / "logs")
    source, monitor, position = None, 1, (40, 20)
    if args.replay:

        def source():
            return ReplaySource(lambda: pictures(args.replay), settings.fps)

    else:
        enable_dpi_awareness()
        displays = list_monitors()
        if not displays:
            raise ValueError("No monitor found")
        primary = next((m.index for m in displays if m.primary), 1)
        monitor = settings.monitor or primary
        if not any(m.index == monitor for m in displays):
            raise ValueError(f"Monitor must be in 1..{len(displays)}")
        # Prefer another display, so that the window does not hide the board.
        free = [m for m in displays if m.index != monitor] or displays
        position = free[0].bounds.left + 40, free[0].bounds.top + 20
    from chessvision.tracking.panel import TrackingPanel
    from chessvision.tracking.service import TrackingService
    from chessvision.tracking.settings import load_settings as tracking_settings

    wanted, panel = tracking_settings(args.config), None
    if wanted.enabled and not args.no_tracking:
        from chessvision.engine.analysis_service import AnalysisService
        from chessvision.engine.engine_config import load_settings as engine_settings

        engine = engine_settings(args.config)
        panel = TrackingPanel(
            TrackingService(wanted),
            engine=AnalysisService(engine) if engine.enabled else None,
        )
        panel.show(args.page - 1)
    controller = Controller(
        load,
        source,
        settings,
        detection,
        args.orientation,
        monitor,
        panel.service.feed if panel else None,
    )
    app = LiveApp(
        controller, replay=bool(args.replay), position=position, tracking=panel
    )
    if args.debug:
        for name in ("grid", "coordinates", "labels", "scores"):
            setattr(app.options, name, True)
    app.run()
    return 0
