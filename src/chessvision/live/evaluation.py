"""Offline measurements of the live pipeline on drawn boards."""

import sys
from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from chessvision.specialist.store import Store

from .models import Frame, LiveSettings
from .recognizer import Recognizer
from .replay import ReplaySource, score
from .robustness import FENS, measure
from .scenes import Painter, Scene
from .transitions import sequences

ROUNDS = 60
STAGES = ("change", "detection", "grid", "preprocess", "inference", "checks", "total")


def _numbers(values) -> dict:
    values = np.asarray(values)
    return dict(
        median=round(float(np.median(values)), 2),
        p95=round(float(np.percentile(values, 95)), 2),
        count=len(values),
    )


def transitions(engine, painter, settings, detection) -> dict:
    return {
        name: score(Recognizer(engine, settings, detection), painter, steps)
        for name, steps in sequences().items()
    }


def benchmark(engine, painter, settings, detection) -> dict:
    """Processing time of 1920x1080 pictures. Screen capture is not included."""
    base = Scene(size=744, at=(200, 100), canvas=(1920, 1080))
    images = [painter.draw(replace(base, fen=fen)) for fen in FENS]
    out = {}
    for kind in ("new position", "one move", "unchanged"):
        times: dict[str, list] = {}
        recognizer = Recognizer(engine, settings, detection)
        pair = images
        if kind == "one move":
            other = replace(base, hidden=("e2",), marked=("e2",))
            pair = [images[0], painter.draw(other)]
        elif kind == "unchanged":
            pair = images[:1]
        for i in range(ROUNDS + 5):
            frame = Frame(pair[i % len(pair)], i, i / 10)
            state = recognizer.process(frame)
            if i >= 5:  # The first rounds include one-time work.
                for name, value in state.timings.items():
                    times.setdefault(name.removesuffix("_ms"), []).append(value)
        out[kind] = {k: _numbers(times[k]) for k in STAGES if k in times}
    return out


def capacity(engine, painter, settings, detection, seconds=2.0) -> float:
    """Processed pictures per second while the position keeps changing."""
    base = Scene(size=744, at=(200, 100), canvas=(1920, 1080))
    images = [painter.draw(replace(base, fen=fen)) for fen in FENS]
    recognizer = Recognizer(engine, settings, detection)
    start, count = perf_counter(), 0
    while (now := perf_counter()) - start < seconds:
        recognizer.process(Frame(images[count % len(images)], count, now))
        count += 1
    return round(count / (perf_counter() - start), 1)


def window(
    load, choice, painter, settings, detection, seconds=5.0, images=None, tracking=None
) -> dict:
    """The real window, fed from memory at 60 pictures per second.

    Without images every picture shows another position than the one before.
    The only missing part is physical screen capture.
    """
    from .app import LiveApp
    from .controller import Controller

    if images is None:
        base = Scene(size=744, at=(200, 100), canvas=(1920, 1080))
        images = [painter.draw(replace(base, fen=fen)) for fen in FENS]
    controller = Controller(
        load,
        lambda: ReplaySource(lambda: images, 60, loop=True),
        replace(settings, backend=choice[0], device=choice[1]),
        detection,
        listener=tracking.service.feed if tracking else None,
    )
    app = LiveApp(controller, replay=True, tracking=tracking)
    try:
        app._open()
        while controller.view().engine is None and not controller.view().error:
            app.step()
        app.key(ord(" "))
        end = perf_counter() + seconds
        while perf_counter() < end:
            app.step()
        found = controller.stats.snapshot()
        found["frames_replaced_before_reading"] = controller.replaced
    finally:
        controller.close()
        cv2.destroyWindow(app.window)
    return {
        k: {a: round(b, 1) for a, b in v.items()} if isinstance(v, dict) else v
        for k, v in found.items()
    }


def evaluate(kind: str, settings: LiveSettings, detection, load) -> dict:
    painter = Painter.from_theme(Store())
    choices = {
        "specialist": ("specialist", settings.device),
        "template": ("template", "cpu"),
    }
    if kind == "benchmark":
        choices["specialist cpu"] = ("specialist", "cpu")
    engines = {name: load(*choice) for name, choice in choices.items()}
    try:
        described = {
            name: dict(name=e.name, device=e.device, info=e.info)
            for name, e in engines.items()
        }
        if kind == "robustness":

            def progress(text):
                print(text, file=sys.stderr)

            result = measure(painter, engines, settings, detection, progress)
        elif kind == "transitions":
            result = {
                name: transitions(e, painter, settings, detection)
                for name, e in engines.items()
            }
        else:
            result = {
                name: dict(
                    milliseconds=benchmark(e, painter, settings, detection),
                    changing_positions_per_second=capacity(
                        e, painter, settings, detection
                    ),
                )
                for name, e in engines.items()
            }
    finally:
        for engine in engines.values():
            engine.close()
    if kind == "benchmark":
        for name, choice in choices.items():
            result[name]["window"] = window(load, choice, painter, settings, detection)
    return dict(
        kind=kind,
        source="drawn from reviewed training boards, no physical capture",
        settings={k: getattr(settings, k) for k in settings.__dataclass_fields__},
        engines=described,
        result=result,
    )
