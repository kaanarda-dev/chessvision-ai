"""Stage latency on stored screenshots. This is not a live frame rate."""

import os
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import DetectionConfig
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.square_processor import batch

from .annotation import open_reference
from .importer import read_image

STAGES = ("load", "detect", "grid", "preprocess", "inference", "total")
WARMUP = 5


def _summary(values) -> dict:
    v = np.asarray(values) * 1000
    return dict(
        samples=len(v),
        mean_ms=float(v.mean()),
        median_ms=float(np.median(v)),
        p95_ms=float(np.percentile(v, 95)),
    )


def measure(folder: Path, model: str, *, run: Path, repeats=10, device="auto") -> dict:
    """Time every stage separately. The CUDA queue is emptied at each border."""
    import torch

    from chessvision.ml.core.device import full_float32
    from chessvision.ml.generalization import select_device, verify

    protocol = io.read(folder / "protocol.json")
    root = Path(protocol["dataset_path"])
    _, records = open_reference(root)
    rows = [r for r in records if r["kind"] == "boards" and r["status"] == "accepted"]
    target = select_device(device).device
    found = verify(run, model, target)
    cuda = target.type == "cuda"
    detector = BoardDetector(DetectionConfig())

    def sync():
        if cuda:
            torch.cuda.synchronize()
        return perf_counter()

    times = {s: [] for s in STAGES}
    missed = set()
    with full_float32(), torch.inference_mode():
        for _ in range(WARMUP):
            found.model(torch.zeros(64, 3, 64, 64, device=target))
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        wall, cpu = perf_counter(), process_time()
        for _ in range(repeats):
            for row in rows:
                a = sync()
                image = read_image(root / row["path"])
                b = sync()
                box = detector.detect(image).bounding_box
                c = sync()
                times["load"].append(b - a)
                times["detect"].append(c - b)
                if box is None:
                    missed.add(row["id"])
                    continue
                extractor = GridExtractor(GridConfig(orientation=row["orientation"]))
                squares = batch(extractor.extract(image, box), mode="rgb")
                d = sync()
                x = torch.from_numpy(
                    np.stack([found.normalizer.apply(s) for s in squares])
                )
                e = sync()
                found.model(x.to(target)).argmax(1).cpu()
                f = sync()
                for name, value in zip(
                    STAGES[2:], (d - c, e - d, f - e, f - b), strict=True
                ):
                    times[name].append(value)
        wall, cpu = perf_counter() - wall, process_time() - cpu
    stages = {k: _summary(v) for k, v in times.items() if v}
    result = dict(
        measured=datetime.now().isoformat(timespec="seconds"),
        model=model,
        device=str(target),
        device_name=torch.cuda.get_device_name() if cuda else "CPU",
        boards=len(rows),
        repeats=repeats,
        missed_boards=sorted(missed),
        stages=stages,
        # Total excludes reading the file, because a live frame is in memory.
        total_definition="detection to class IDs, detected boards only",
        estimated_fps=(
            1000 / stages["total"]["median_ms"] if "total" in stages else None
        ),
        estimated_fps_note="Computed from latency. No live capture was measured.",
        cpu_utilization_of_one_core=cpu / wall,
        cpu_utilization_of_machine=cpu / wall / (os.cpu_count() or 1),
        gpu_peak_allocated_mib=(
            torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        ),
        gpu_peak_reserved_mib=(
            torch.cuda.max_memory_reserved() / 2**20 if cuda else None
        ),
    )
    io.write(folder / "performance.json", result)
    return result
