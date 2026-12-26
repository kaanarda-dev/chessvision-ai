"""Streaming training-only measurements, without model inference."""

from collections import Counter, defaultdict
from dataclasses import asdict
from time import perf_counter

import cv2
import numpy as np
import psutil

from chessvision.dataset import manifest as io

from .models import OPS
from .validation import clipped


def _latency(times, n):
    return dict(
        mean_ms=float(np.mean(times) * 1000),
        median_ms=float(np.median(times) * 1000),
        p95_ms=float(np.percentile(times, 95) * 1000),
        images_s=n / sum(times),
    )


class Meter:
    def __init__(self):
        self.times = []
        self.ops = Counter()
        self.reasons = Counter()
        self.metrics = Counter()

    def add(self, result, duration, values):
        self.times.append(duration)
        self.ops.update(result.operations.keys())
        self.reasons.update(result.rejected)
        self.metrics.update(values)

    def summary(self, name, group):
        n = len(self.times)
        rejected = self.reasons.total()
        attempts = n + rejected - self.metrics["fallback"]
        return dict(
            preset=name,
            group=group,
            images=n,
            unchanged_pct=100 * self.metrics["unchanged"] / n,
            rejected_views_pct=100 * self.metrics["rejected"] / n,
            rejected_attempts=rejected,
            rejected_attempt_pct=100 * rejected / attempts,
            fallback_pct=100 * self.metrics["fallback"] / n,
            brightness_delta=self.metrics["brightness"] / n,
            contrast_delta=self.metrics["contrast"] / n,
            abs_brightness_delta=self.metrics["abs_brightness"] / n,
            abs_contrast_delta=self.metrics["abs_contrast"] / n,
            clipped_pct=100 * self.metrics["clip"] / n,
            original_clipped_pct=100 * self.metrics["original_clip"] / n,
            **_latency(self.times, n),
            **{k: self.ops[k] for k in OPS},
            reasons=dict(self.reasons),
        )


def _moments(image):
    mean, std = cv2.meanStdDev(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    return float(mean.item()), float(std.item())


def evaluate(data, configs, epoch=0, views=2, count=None):
    if data.split != "train" or views < 1 or not len(data):
        raise ValueError("Expected training samples and positive views")
    process = psutil.Process()
    peak = process.memory_info().rss
    start = perf_counter()
    meters = defaultdict(Meter)
    ids = data.order(epoch)[:count]
    for j, i in enumerate(ids):
        r = data.rows[i]
        image = data.load(i)
        m, s = _moments(image)
        orig = clipped(image)
        for cfg in configs:
            for v in range(views):
                t = perf_counter()
                result = data.transform(i, image, epoch, v, cfg)
                duration = perf_counter() - t
                if result.class_id != r["class_id"] or not result.valid:
                    raise ValueError("Invalid augmented result")
                a, b = _moments(result.image)
                values = dict(
                    unchanged=result.status != "augmented",
                    rejected=bool(result.rejected),
                    fallback=result.status == "fallback",
                    brightness=a - m,
                    contrast=b - s,
                    abs_brightness=abs(a - m),
                    abs_contrast=abs(b - s),
                    original_clip=orig,
                    clip=clipped(result.image),
                )
                for group in (
                    "all",
                    "occupied" if r["class_id"] else "vacant",
                    r["class_name"],
                ):
                    meters[cfg.name, group].add(result, duration, values)
        if j % 32 == 0 or j == len(ids) - 1:
            peak = max(peak, process.memory_info().rss)
        if (j + 1) % 500 == 0:
            print(f"Evaluated {j + 1}/{len(ids)} training sources", flush=True)
    rows = [m.summary(*k) for k, m in meters.items()]
    report = dict(
        version=data.version,
        seed=data.seed,
        epoch=epoch,
        views=views,
        samples=len(ids),
        elapsed_s=perf_counter() - start,
        peak_sampled_rss=peak,
        configs=[asdict(c) for c in configs],
        groups=rows,
    )
    io.write(data.output / "evaluation.json", report)
    io.write_csv(data.output / "evaluation.csv", rows)
    return report


def benchmark(data, epoch=0, count=1024, sizes=(1, 16, 32, 64, 128)):
    if data.split != "train" or not len(data) or count < 1:
        raise ValueError("Expected training samples")
    process = psutil.Process()
    order = data.order(epoch)
    rows = []
    data.item(order[0], epoch)
    for size in sizes:
        if size < 1:
            raise ValueError("Expected positive batch size")
        times = []
        load = aug = norm = 0.0
        peak = process.memory_info().rss
        n = max(size, count // size * size)
        for offset in range(0, n, size):
            indexes = [order[j % len(order)] for j in range(offset, offset + size)]
            start = perf_counter()
            raw = [data.load(i) for i in indexes]
            t = perf_counter()
            results = [
                data.transform(i, x, epoch) for i, x in zip(indexes, raw, strict=True)
            ]
            t2 = perf_counter()
            images = np.stack([data.norm.apply(r.image) for r in results])
            labels = np.asarray([r.class_id for r in results], dtype=np.int64)
            end = perf_counter()
            times.append(end - start)
            load += t - start
            aug += t2 - t
            norm += end - t2
            peak = max(peak, process.memory_info().rss)
            del images, labels, raw, results
        rows.append(
            dict(
                batch=size,
                batches=len(times),
                images=n,
                **_latency(times, n),
                load_ms_per_image=1000 * load / n,
                augment_ms_per_image=1000 * aug / n,
                normalize_stack_ms_per_image=1000 * norm / n,
                peak_sampled_rss=peak,
            )
        )
    io.write(
        data.output / "benchmark.json",
        dict(
            version=data.version,
            epoch=epoch,
            seed=data.seed,
            config=asdict(data.config),
            rows=rows,
        ),
    )
    io.write_csv(data.output / "benchmark.csv", rows)
    return rows
