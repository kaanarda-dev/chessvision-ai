"""Latency of the frozen methods on training and validation screenshots."""

import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from chessvision.dataset import manifest as io
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import DetectionConfig
from chessvision.evaluation.real.annotation import board_squares
from chessvision.evaluation.real.importer import read_image

from ..core.device import full_float32, select_device
from . import selection as chosen
from .campaign import matchers, networks
from .protocol import load

WARMUP = 10
MIB = 2**20


def summary(seconds) -> dict:
    v = np.asarray(seconds) * 1000
    return dict(
        samples=len(v),
        mean_ms=float(v.mean()),
        median_ms=float(np.median(v)),
        p95_ms=float(np.percentile(v, 95)),
    )


def measure(run: Path, store_root: Path, *, repeats: int = 20) -> dict:
    """Every stage separately. The CUDA queue is empty at each border."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Repeats must be a positive integer")
    protocol, selection = load(run), chosen.read(run)
    rows = [
        r
        for r in io.rows(Path(protocol["export"]) / "manifests/boards.jsonl")
        if r["split"] != "test" and r["status"] == "verified"
    ]
    images = [read_image(store_root / r["raw_path"]) for r in rows]
    detector = BoardDetector(DetectionConfig())
    names = ["model_c"] + [
        v["representative"] for v in selection["strategies"].values()
    ]
    targets = [torch.device("cpu")]
    if select_device("auto").device.type == "cuda":
        targets.append(torch.device("cuda", 0))
    methods, common = {}, dict(detect=[], squares=[])
    boxes = []
    for _ in range(repeats):
        boxes = []
        for r, image in zip(rows, images, strict=True):
            a = perf_counter()
            box = detector.detect(image).bounding_box
            b = perf_counter()
            boxes.append(box)
            common["detect"].append(b - a)
            if box is not None:
                board_squares(image, box, r["orientation"])
                common["squares"].append(perf_counter() - b)
    usable = [
        (r, i) for r, i, box in zip(rows, images, boxes, strict=True) if box is not None
    ]
    if not usable:
        raise ValueError("No diagnostic board was detected")
    process = psutil.Process()

    def pipeline(classify):
        times = []
        for _ in range(repeats):
            for r, image in usable:
                a = perf_counter()
                box = detector.detect(image).bounding_box
                classify(board_squares(image, box, r["orientation"]))
                times.append(perf_counter() - a)
        return summary(times)

    sample = [board_squares(i, r["box"], r["orientation"]) for r, i in usable]
    for name, matcher in matchers(protocol, selection).items():
        single, batch = [], []
        matcher.predict(sample[0])
        for n in range(repeats * len(sample)):
            squares = sample[n % len(sample)]
            a = perf_counter()
            matcher.predict(squares[n % 64][None])
            b = perf_counter()
            matcher.predict(squares)
            single.append(b - a)
            batch.append(perf_counter() - b)
        methods[f"{name} cpu"] = dict(
            single=summary(single),
            board=summary(batch),
            end_to_end=pipeline(matcher.predict),
            rss_mib=process.memory_info().rss / MIB,
        )
    for target in targets:
        cuda = target.type == "cuda"

        def sync(cuda=cuda):
            if cuda:
                torch.cuda.synchronize()
            return perf_counter()

        for name, found in networks(run, protocol, selection, names, target).items():

            def prepare(squares, found=found):
                return torch.from_numpy(
                    np.stack([found.normalizer.apply(s) for s in squares])
                )

            def infer(x, found=found, target=target):
                return found.model(x.to(target)).argmax(1).cpu()

            with full_float32(), torch.inference_mode():
                for _ in range(WARMUP):
                    infer(prepare(sample[0]))
                    infer(prepare(sample[0][:1]))
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                times = dict(preprocess=[], single=[], board=[])
                for n in range(repeats * len(sample)):
                    squares = sample[n % len(sample)]
                    a = sync()
                    x = prepare(squares)
                    b = sync()
                    infer(x[:1])
                    c = sync()
                    infer(x)
                    d = sync()
                    for key, value in zip(times, (b - a, c - b, d - c), strict=True):
                        times[key].append(value)
                methods[f"{name} {target.type}"] = {
                    k: summary(v) for k, v in times.items()
                } | dict(
                    end_to_end=pipeline(
                        lambda s, infer=infer, prepare=prepare: infer(prepare(s))
                    ),
                    rss_mib=process.memory_info().rss / MIB,
                    gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / MIB
                    if cuda
                    else None,
                    gpu_peak_reserved_mib=torch.cuda.max_memory_reserved() / MIB
                    if cuda
                    else None,
                )
    result = dict(
        measured=datetime.now().isoformat(timespec="seconds"),
        images="stored training and validation screenshots, no test board",
        boards=len(rows),
        detected=len(usable),
        repeats=repeats,
        cpu_threads=torch.get_num_threads(),
        logical_cpus=os.cpu_count(),
        gpu=torch.cuda.get_device_name() if len(targets) > 1 else None,
        common={k: summary(v) for k, v in common.items()},
        end_to_end_definition="image in memory to 64 classes, without screen capture",
        methods=methods,
    )
    io.write(run / "benchmark.json", result)
    return result
