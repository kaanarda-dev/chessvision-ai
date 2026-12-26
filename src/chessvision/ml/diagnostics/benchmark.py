"""Synchronized model and data-pipeline timings."""

from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

from ..data.dataloader import close_loader, make_loader
from ..data.torch_dataset import open_split
from ..models.registry import build_model

SIZES = (1, 8, 16, 32, 64, 128)
MIB = 2**20


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(function, device, *, warmup=5, minimum=8, budget=1.0) -> dict:
    """Repeat for about budget seconds after warmup and report milliseconds."""
    for _ in range(warmup):
        function()
    _sync(device)
    times, end = [], perf_counter() + budget
    while len(times) < minimum or perf_counter() < end:
        start = perf_counter()
        function()
        _sync(device)
        times.append((perf_counter() - start) * 1000)
    return dict(
        median_ms=float(np.median(times)),
        mean_ms=float(np.mean(times)),
        p95_ms=float(np.percentile(times, 95)),
        repeats=len(times),
    )


def benchmark_model(config, device, sizes=SIZES, *, amp=False, budget=1.0) -> dict:
    """Measure inference, the training step and host transfer separately."""
    device = torch.device(device)
    gpu = device.type == "cuda"
    if amp and not gpu:
        raise ValueError("Mixed precision is only measured on CUDA")
    rng = torch.Generator().manual_seed(config.experiment.seed)
    rows = []
    warmup = 10 if gpu else 2
    minimum = 20 if gpu else 5
    options = dict(warmup=warmup, minimum=minimum, budget=budget)
    if gpu and budget:
        # Laptop GPUs idle at low clocks. Load the device before the first timing.
        load = torch.randn(2048, 2048, device=device)
        timed(lambda: load @ load, device, budget=3.0)
        del load
    for size in sizes:
        try:
            host = torch.randn(size, 3, 64, 64, generator=rng)
            y = (torch.arange(size) % config.model.classes).to(device)
            x = host.to(device)
            model = build_model(config.model, config.experiment.seed).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)

            def forward(batch, net=model):
                with torch.autocast(device.type, torch.float16, enabled=amp):
                    return net(batch)

            def backward(batch=x, labels=y, net=model, grads=scaler):
                net.zero_grad(set_to_none=True)
                with torch.autocast(device.type, torch.float16, enabled=amp):
                    loss = nn.functional.cross_entropy(net(batch), labels)
                grads.scale(loss).backward()
                return loss

            def update(opt=optimizer, grads=scaler):
                grads.step(opt)
                grads.update()

            if gpu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            model.eval()
            with torch.inference_mode():
                infer = timed(lambda f=forward, b=x: f(b), device, **options)
            inference_peak = torch.cuda.max_memory_allocated() if gpu else 0
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            model.train()
            train = timed(backward, device, **options)

            def step(run=backward, apply=update):
                run()
                apply()

            full = timed(step, device, **options)
            # Gradients remain in place, so the update can be timed on its own.
            single = timed(update, device, **options)
            loss = float(backward().detach())
            row = dict(
                batch=size,
                status="ok",
                inference=infer,
                inference_images_s=1000 * size / infer["median_ms"],
                forward_backward=train,
                train_step=full,
                optimizer=single,
                train_images_s=1000 * size / full["median_ms"],
                finite=bool(np.isfinite(loss)),
                process_rss_mib=psutil.Process().memory_info().rss / MIB,
            )
            if gpu:
                pinned = host.pin_memory()
                row.update(
                    inference_peak_mib=inference_peak / MIB,
                    allocated_mib=torch.cuda.memory_allocated() / MIB,
                    train_peak_mib=torch.cuda.max_memory_allocated() / MIB,
                    reserved_mib=torch.cuda.memory_reserved() / MIB,
                    transfer_pageable=timed(
                        lambda b=host: b.to(device), device, budget=0.2
                    ),
                    transfer_pinned=timed(
                        lambda b=pinned: b.to(device, non_blocking=True),
                        device,
                        budget=0.2,
                    ),
                )
            rows.append(row)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append(dict(batch=size, status="out of memory"))
    return dict(
        device=str(device),
        precision="float16 autocast" if amp else "float32",
        cudnn_tf32=gpu and torch.backends.cudnn.allow_tf32,
        threads=torch.get_num_threads(),
        input="random standardized tensors already on the device",
        rows=rows,
    )


def _memory():
    """Parent RSS, then summed RSS and private memory of worker processes."""
    parent = psutil.Process()
    rss = private = 0
    for child in parent.children(recursive=True):
        try:
            info = child.memory_info()
        except psutil.NoSuchProcess:
            continue
        rss += info.rss
        private += getattr(info, "private", info.rss)
    return parent.memory_info().rss / MIB, rss / MIB, private / MIB


def benchmark_loader(
    root,
    config,
    device,
    *,
    workers=(0, 2, 4, 6),
    sizes=(16, 32, 64, 128),
    samples=768,
    cache_mib=0,
    persistent=True,
    prefetch=2,
    pin_memory="auto",
    output=None,
) -> list[dict]:
    """Time startup in epoch 0, then a complete second epoch with live workers.

    With a cache the first epoch covers the whole split, so epoch 1 is warm.
    """
    device = torch.device(device)
    limit = None if cache_mib else samples
    rows = []
    for count in workers:
        for size in sizes:
            data = open_split(
                root,
                augmentation=config.data.augmentation,
                seed=config.experiment.seed,
                cache_mib=cache_mib,
                output=output,
            )
            loader = make_loader(
                data,
                size,
                count,
                pin_memory=pin_memory,
                device=device,
                persistent=persistent,
                prefetch=prefetch,
                limit=limit,
            )
            try:
                start = perf_counter()
                iterator = iter(loader)
                next(iterator)
                startup = perf_counter() - start
                if count or cache_mib:  # Fill the cache and settle all workers.
                    for _ in iterator:
                        pass
                first = perf_counter() - start
                del iterator
                loader.sampler.set_epoch(1)
                psutil.cpu_percent()
                waits, images = [], 0
                start = last = perf_counter()
                for x, _ in loader:
                    now = perf_counter()
                    waits.append((now - last) * 1000)
                    images += len(x)
                    memory = _memory() if len(waits) == len(loader) // 2 + 1 else None
                    if memory:
                        parent, children, private = memory
                    last = perf_counter()
                elapsed = perf_counter() - start
                rows.append(
                    dict(
                        workers=count,
                        batch=size,
                        cache_mib=cache_mib,
                        persistent=persistent and count > 0,
                        prefetch=prefetch if count else None,
                        pinned=loader.pin_memory,
                        startup_s=startup,
                        first_epoch_s=first if count or cache_mib else None,
                        images=images,
                        images_s=images / elapsed,
                        batch_mean_ms=1000 * elapsed / len(waits),
                        wait_p95_ms=float(np.percentile(waits, 95)),
                        cpu_percent=psutil.cpu_percent(),
                        parent_rss_mib=parent,
                        workers_rss_mib=children,
                        workers_private_mib=private,
                    )
                )
            finally:
                close_loader(loader)
    return rows


def benchmark_end_to_end(root, config, device, *, output=None, batches=16) -> dict:
    """Temporary training steps from disk to optimizer. Weights are discarded."""
    device = torch.device(device)
    cfg = config.data
    data = open_split(
        root,
        augmentation=cfg.augmentation,
        seed=config.experiment.seed,
        cache_mib=cfg.cache_mib,
        output=output,
    )
    limit = min(len(data), batches * cfg.batch_size)
    loader = make_loader(
        data,
        cfg.batch_size,
        cfg.num_workers,
        pin_memory=cfg.pin_memory,
        device=device,
        limit=None if cfg.cache_mib else limit,
    )
    model = build_model(config.model, config.experiment.seed).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step(x, y):
        x, y = (t.to(device, non_blocking=True) for t in (x, y))
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
        _sync(device)

    try:
        # Warm workers, cache and kernels first. Only one batch updates weights.
        for i, (x, y) in enumerate(loader):
            if not i:
                step(x, y)
        loader.sampler.limit = limit
        loader.sampler.set_epoch(1)
        images = 0
        waiting = 0.0
        start = last = perf_counter()
        for x, y in loader:
            waiting += perf_counter() - last
            step(x, y)
            images += len(x)
            last = perf_counter()
        elapsed = perf_counter() - start
    finally:
        close_loader(loader)
    return dict(
        device=str(device),
        batch=cfg.batch_size,
        workers=cfg.num_workers,
        cache_mib=cfg.cache_mib,
        augmentation=cfg.augmentation,
        images=images,
        images_s=images / elapsed,
        loader_wait_percent=100 * waiting / elapsed,
        note="Bounded timing probe after a warm pass, temporary weights",
    )
