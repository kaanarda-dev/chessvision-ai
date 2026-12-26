"""Sequential, resumable execution of the controlled experiments."""

import gc
import logging
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import yaml

from chessvision.augmentation.presets import preset
from chessvision.dataset import manifest as io

from ..core.checkpoints import dataset_info, load_checkpoint, save_checkpoint
from ..core.configuration import MLConfig
from ..core.device import environment, full_float32, select_device
from ..core.reproducibility import experiment as reproducible
from ..data.dataloader import close_loader, make_loader
from ..data.torch_dataset import CachedSource, ChessSquares, open_split
from ..models.registry import build_model
from .analysis import prediction_rows
from .experiment import (
    EXPERIMENTS,
    check_disk,
    new_run,
    read_status,
    software,
    state_fingerprint,
    stream_seed,
    training_lock,
    with_experiment,
    write_status,
)
from .metrics import confusion_matrix, early_stop_epoch, selection_key, summarize
from .monitoring import Dashboard, GpuSampler, process_memory
from .optimizer import build_optimizer
from .trainer import TracedSquares, evaluate, rejection_counts, train_epoch

log = logging.getLogger("chessvision.ml")
MIB = 2**20
ENTRY = 64 * 64 * 4 + 2  # RGB, mask and two flags
FLAT = ("rejections", "order_sha256")


def open_data(root: Path, config: MLConfig, audit: Path | None):
    """Open train and validation only. Both share one total cache budget."""
    options = dict(seed=config.experiment.seed, output=audit)
    validation = open_split(
        root, "validation", augmentation="none", cache_mib=0, **options
    )
    budget = config.data.cache_mib
    reserve = min(budget, -(-len(validation) * ENTRY // MIB))
    validation = open_split(
        root, "validation", augmentation="none", cache_mib=reserve, **options
    )
    train = open_split(
        root,
        "train",
        augmentation=config.data.augmentation,
        cache_mib=budget - reserve,
        **options,
    )
    return TracedSquares(train.source), validation


def cache_bytes(source: CachedSource) -> int:
    if not source.cached:
        return 0
    return sum(t.nbytes for t in (source.images, source.masks, source.ready))


def create_run(root: Path, dataset: Path, config: MLConfig, keys, audit=None) -> Path:
    """Verify data once, then store the only copy of the initial weights."""
    root.mkdir(parents=True, exist_ok=True)
    check_disk(root, 2 * 2**30)
    source = open_split(
        dataset, "train", augmentation="none", seed=config.experiment.seed, output=audit
    ).source
    data, normalization = dataset_info(source)
    model = build_model(config.model, config.experiment.seed)
    run = new_run(root)
    save_checkpoint(
        run / "shared_initialization/initial.pt",
        model,
        config,
        kind="diagnostic",
        dataset=data,
        normalization=normalization,
    )
    io.write(
        run / "run.json",
        dict(
            run_id=run.name,
            created=datetime.now().isoformat(timespec="seconds"),
            planned=list(keys),
            config=config.to_dict(),
            dataset=data,
            dataset_path=str(dataset),
            audit=None if audit is None else str(audit),
            normalization=normalization,
            initial_fingerprint=state_fingerprint(model.state_dict()),
            software=software(),
            environment=environment(),
        ),
    )
    return run


def _write_history(folder: Path, history: list[dict]) -> None:
    rows = [{k: v for k, v in row.items() if k not in FLAT} for row in history]
    io.write_csv(folder / "history.csv", rows)
    io.write(folder / "history.json", history)


def _initial_model(run: Path, info: dict, device):
    loaded = load_checkpoint(
        run / "shared_initialization/initial.pt",
        kind="diagnostic",
        dataset=info["dataset"],
        normalization=info["normalization"],
    )
    actual = state_fingerprint(loaded.model.state_dict())
    if actual != info["initial_fingerprint"]:
        raise ValueError("Shared initial weights changed")
    return loaded.model.to(device), actual


def run_experiment(run: Path, key: str, number=1, total=1, dashboard=None) -> dict:
    """Train or resume one experiment. A completed one is returned unchanged."""
    info = io.read(run / "run.json")
    spec = EXPERIMENTS[key]
    folder = run / spec.folder
    folder.mkdir(exist_ok=True)
    status = read_status(folder)
    if status["state"] == "completed":
        return io.read(folder / "metrics.json")
    config = with_experiment(MLConfig.from_mapping(info["config"]), spec)
    device = select_device(config.device.target).device
    if config.device.mixed_precision:
        raise ValueError("Phase 7 experiments use full precision only")
    now = software()
    for name in ("source_sha256", "torch", "numpy", "opencv"):
        if now[name] != info["software"][name]:
            log.warning("%s changed since this run was created", name)
    state = dict(epoch=status["epoch"])
    dashboard = dashboard or Dashboard()
    precision = nullcontext() if config.device.tf32 else full_float32()
    seed = config.experiment.seed
    sampler = GpuSampler(device.type == "cuda")
    try:
        with reproducible(seed, config.experiment.deterministic), precision:
            result = _fit(
                run, folder, spec, info, config, device, sampler, dashboard, state,
                (number, total),
            )  # fmt: skip
        write_status(folder, "completed", config.training.epochs)
        return result
    except KeyboardInterrupt:
        write_status(folder, "interrupted", state["epoch"], "Stopped by the user")
        dashboard.write(f"Durduruldu. Kaydedilen son epoch: {state['epoch']}")
        raise
    except Exception as exc:
        write_status(folder, "failed", state["epoch"], f"{type(exc).__name__}: {exc}")
        raise
    finally:
        sampler.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _fit(run, folder, spec, info, config, device, sampler, dashboard, state, place):
    audit = Path(info["audit"]) if info["audit"] else None
    train, validation = open_data(Path(info["dataset_path"]), config, audit)
    data, normalization = dataset_info(train.source)
    if data != info["dataset"] or normalization != info["normalization"]:
        raise ValueError("Dataset or normalization differs from this run")
    contract = dict(dataset=data, normalization=normalization)
    model, initial = _initial_model(run, info, device)
    optimizer, scheduler, groups = build_optimizer(model, config.training)
    history, best = [], None
    last = folder / "last.pt"
    if last.is_file():
        saved = load_checkpoint(last, kind="trained", **contract)
        record = saved.data["training"]
        if saved.config != config or record["experiment"] != spec.key:
            raise ValueError("Checkpoint belongs to a different configuration")
        model.load_state_dict(saved.model.state_dict())
        optimizer.load_state_dict(saved.data["optimizer"])
        scheduler.load_state_dict(saved.data["scheduler"])
        history = record["history"]
        best = max(history, key=selection_key)
        # A stop between the checkpoint and the log leaves an older log behind.
        _write_history(folder, history)
    state["epoch"] = len(history)
    io.atomic(
        folder / "config.yaml",
        yaml.safe_dump(
            dict(
                experiment=asdict(spec),
                config=config.to_dict(),
                resolved_augmentation=asdict(train.source.config),
                optimizer_groups=groups,
                initial_fingerprint=initial,
                **contract,
                software=software(),
            ),
            sort_keys=False,
            allow_unicode=True,
        ).encode("utf8"),
    )
    write_status(folder, "running", state["epoch"])
    size, workers = config.data.batch_size, config.data.num_workers
    options = dict(pin_memory=config.data.pin_memory, device=device)
    loader = make_loader(train, size, workers, **options)
    # Validation is cached and has no random work, so it needs no processes.
    checker = make_loader(validation, size, 0, **options)
    dashboard.start(spec.name, *place, config, len(history))
    gpu = device.type == "cuda"
    try:
        for epoch in range(len(history) + 1, config.training.epochs + 1):
            check_disk(folder)
            row = _epoch(
                model, optimizer, scheduler, loader, checker, config, device,
                epoch, best, dashboard,
            )  # fmt: skip
            row.update(sampler.take())
            history.append(row)
            is_best = best is None or selection_key(row) > selection_key(best)
            best = row if is_best else best
            record = dict(
                run_id=info["run_id"],
                experiment=spec.key,
                name=spec.name,
                augmentation=spec.augmentation,
                initial_fingerprint=initial,
                model_fingerprint=state_fingerprint(model.state_dict()),
                best_epoch=best["epoch"],
                history=history,
            )
            common = dict(kind="trained", epoch=epoch, metrics=row, **contract)
            # Best first: if saving stops in between, resuming repeats this epoch
            # deterministically and writes the same file again.
            if is_best:
                save_checkpoint(
                    folder / "best.pt", model, config, training=record, **common
                )
            save_checkpoint(
                last,
                model,
                config,
                optimizer=optimizer,
                scheduler=scheduler,
                include_random_state=True,
                training=record,
                **common,
            )
            state["epoch"] = epoch
            _write_history(folder, history)
            write_status(folder, "running", epoch)
            dashboard.epoch(row, best)
        memory = dict(
            process_memory(),
            train_cache_mib=cache_bytes(train.source) / MIB,
            validation_cache_mib=cache_bytes(validation.source) / MIB,
            cache_budget_mib=config.data.cache_mib,
        )
    finally:
        close_loader(loader)
        close_loader(checker)
    return _finish(
        folder, spec, config, device, train, validation, history, memory, groups,
        contract, gpu,
    )  # fmt: skip


def _epoch(
    model, optimizer, scheduler, loader, checker, config, device, epoch, best, dashboard
):
    start = perf_counter()
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    # Dropout has its own stream per epoch. Order and augmentation derive their
    # keys from (seed, version, sample, epoch) and never read this generator.
    torch.manual_seed(stream_seed(config.experiment.seed, "training", epoch))
    loader.sampler.set_epoch(epoch - 1)
    rate = optimizer.param_groups[0]["lr"]
    score = best["val_macro_f1"] if best else 0.0

    def progress(index, batches, loss, accuracy, speed):
        dashboard.batch(epoch, index, batches, loss, accuracy, speed, score, rate)

    fit = train_epoch(model, loader, optimizer, config, device, progress)
    scheduler.step()
    out = evaluate(model, checker, device)
    matrix = confusion_matrix(out["labels"], out["logits"].argmax(1).numpy())
    scores = summarize(matrix)
    indices = fit["trace"][:, 0]
    if len(set(indices.tolist())) != len(loader.sampler):
        raise ValueError("An epoch must visit every training sample exactly once")
    memory = process_memory()
    row = dict(
        epoch=epoch,
        learning_rate=rate,
        train_loss=fit["loss"],
        val_loss=out["loss"],
        train_accuracy=fit["accuracy"],
        val_accuracy=scores["accuracy"],
        val_macro_precision=scores["macro_precision"],
        val_macro_recall=scores["macro_recall"],
        val_macro_f1=scores["macro_f1"],
        val_weighted_f1=scores["weighted_f1"],
        val_white_recall=scores["groups"]["white"]["recall"],
        val_black_recall=scores["groups"]["black"]["recall"],
        val_empty_recall=scores["groups"]["empty"]["recall"],
        gradient_norm_mean=fit["gradient_norm_mean"],
        gradient_norm_min=fit["gradient_norm_min"],
        gradient_norm_max=fit["gradient_norm_max"],
        train_samples=fit["samples"],
        train_batches=fit["batches"],
        train_seconds=fit["seconds"],
        val_seconds=out["seconds"],
        train_images_s=fit["samples"] / fit["seconds"],
        val_images_s=len(out["labels"]) / out["seconds"],
        gpu_allocated_mib=torch.cuda.memory_allocated() / MIB if gpu else None,
        gpu_peak_mib=torch.cuda.max_memory_allocated() / MIB if gpu else None,
        gpu_reserved_mib=torch.cuda.memory_reserved() / MIB if gpu else None,
        cpu_percent=_cpu(),
        **{k: memory[k] for k in ("parent_rss_mib", "workers_rss_mib")},
        workers_private_mib=memory["workers_private_mib"],
        rejections=rejection_counts(fit["trace"], fit["labels"]),
        order_sha256=sha256(indices.tobytes()).hexdigest(),
    )
    row["epoch_seconds"] = perf_counter() - start
    return row


def _cpu() -> float:
    import psutil

    return psutil.cpu_percent()


def _finish(
    folder, spec, config, device, train, validation, history, memory, groups,
    contract, gpu,
):  # fmt: skip
    """Reload checkpoints and score them again instead of trusting history."""
    size = config.data.batch_size
    options = dict(pin_memory=config.data.pin_memory, device=device)
    checker = make_loader(validation, size, 0, **options)
    # Clean pixels and eval mode separate generalization from augmentation.
    # The copy shares verified cached pixels and changes only the profile.
    source = copy(train.source)
    source.config = preset("none")
    clean = make_loader(ChessSquares(source), size, 0, **options)
    results = {}
    for name in ("best", "last"):
        saved = load_checkpoint(
            folder / f"{name}.pt", device, kind="trained", **contract
        )
        out = evaluate(saved.model, checker, device)
        matrix = confusion_matrix(out["labels"], out["logits"].argmax(1).numpy())
        scores = summarize(matrix)
        recorded = history[saved.data["epoch"] - 1]
        if (
            scores["macro_f1"] != recorded["val_macro_f1"]
            or abs(out["loss"] - recorded["val_loss"]) > 1e-6
        ):
            raise ValueError(f"Reloaded {name} checkpoint does not match its history")
        seen = evaluate(saved.model, clean, device)
        hits = seen["logits"].argmax(1).numpy() == seen["labels"]
        results[name] = dict(
            epoch=saved.data["epoch"],
            validation_loss=out["loss"],
            validation=scores,
            confusion=matrix.tolist(),
            clean_train_loss=seen["loss"],
            clean_train_accuracy=float(hits.mean()),
            model_fingerprint=state_fingerprint(saved.model.state_dict()),
        )
        if name == "best":
            order = validation.source.order(0)
            rows = prediction_rows(validation.source, order, out)
            io.write_csv(folder / "validation_predictions.csv", rows)
    report = dict(
        experiment=asdict(spec),
        epochs=len(history),
        training_seconds=sum(r["epoch_seconds"] for r in history),
        gpu_peak_mib=max(r["gpu_peak_mib"] for r in history) if gpu else None,
        early_stop_epoch_at_patience_7=early_stop_epoch(history),
        memory=memory,
        optimizer_groups=groups,
        **results,
    )
    io.write(folder / "metrics.json", report)
    return report


def run_planned(run: Path, keys=None) -> list[dict]:
    """Execute experiments one after another under a single process lock."""
    keys = list(keys or io.read(run / "run.json")["planned"])
    dashboard = Dashboard()
    with training_lock(run.parent):
        return [
            run_experiment(run, key, i, len(keys), dashboard)
            for i, key in enumerate(keys, 1)
        ]
