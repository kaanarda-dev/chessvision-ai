"""Six sequential, resumable runs built from the Phase 7 training parts."""

import gc
import logging
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from chessvision.augmentation.loader import Normalizer
from chessvision.dataset import manifest as io
from chessvision.specialist.settings import Augmentation
from chessvision.specialist.training_data import SpecialistData, balanced_order

from .. import generalization
from ..core.checkpoints import load_checkpoint, save_checkpoint
from ..core.device import environment, full_float32, select_device
from ..core.reproducibility import experiment as reproducible
from ..models.registry import build_model
from ..training.experiment import (
    check_disk,
    read_status,
    software,
    state_fingerprint,
    stream_seed,
    training_lock,
    write_status,
)
from ..training.metrics import confusion_matrix, selection_key, summarize
from ..training.monitoring import Dashboard, GpuSampler, process_memory
from ..training.optimizer import build_optimizer
from ..training.trainer import STATUS, evaluate, rejection_counts, train_epoch
from .protocol import STRATEGIES, Plan, file_sha256, load, plan_of, run_name

log = logging.getLogger("chessvision.ml")
MIB = 2**20
LARGE = ("rejections", "swaps", "val_class_recall", "order_sha256")


class Squares(Dataset):
    """Torch view of one split with one strategy's normalization."""

    def __init__(self, source: SpecialistData, normalization: dict):
        self.source = source
        self.normalizer = Normalizer(normalization["mean"], normalization["std"])
        self.swaps: Counter = Counter()

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        index, repeat = key if isinstance(key, tuple) else (int(key), 0)
        found, swap = self.source.result(index, repeat)
        if swap:
            self.swaps[swap] += 1
        rejected = found.rejected
        trace = [
            index,
            STATUS.index(found.status),
            len(rejected),
            rejected.count("clipping"),
        ]
        return (
            torch.from_numpy(self.normalizer.apply(found.image)),
            torch.tensor(found.class_id, dtype=torch.long),
            torch.tensor(trace, dtype=torch.long),
        )


class ClassAware(torch.utils.data.Sampler):
    """Same order for both strategies with the same seed and epoch."""

    def __init__(self, rows, seed: int, plan: Plan):
        self.rows, self.seed, self.plan, self.epoch = rows, seed, plan, 0

    def __iter__(self):
        return iter(
            balanced_order(
                self.rows,
                self.seed,
                self.epoch,
                piece_draws=self.plan.piece_draws,
                empty_draws=self.plan.empty_draws,
            )
        )

    def __len__(self):
        return self.plan.draws


def general_model(protocol: dict, device="cpu"):
    """Model C as loaded by Phase 8, with its file checked byte for byte."""
    source = protocol["strategies"]["fine_tune"]["source"]
    path = Path(source["path"])
    if file_sha256(path) != source["file_sha256"]:
        raise ValueError("The Phase 7 Model C checkpoint file changed")
    found = generalization.verify(path.parent.parent, source["experiment"], device)
    if found.fingerprint != source["model_fingerprint"]:
        raise ValueError("Model C differs from the frozen protocol")
    return found


def describe_general(run: Path, key: str = "C") -> dict:
    """Identity of the pretrained weights for the protocol."""
    found = generalization.verify(run, key, "cpu")
    path = run / generalization.EXPERIMENTS[key].folder / "best.pt"
    return found.record | dict(
        run=run.name, path=str(path), file_sha256=file_sha256(path)
    )


def open_parts(protocol: dict, seed: int) -> tuple[SpecialistData, SpecialistData]:
    folder = Path(protocol["export"])
    train = SpecialistData(
        folder,
        "train",
        augmentation=Augmentation(**protocol["augmentation"]),
        seed=seed,
    )
    validation = SpecialistData(folder, "validation", seed=seed)
    for data, name in ((train, "training"), (validation, "validation")):
        if data.info["signature"] != protocol["dataset"]["fingerprint"]:
            raise ValueError("The dataset differs from the frozen protocol")
        if [r["sample_id"] for r in data.rows] != protocol[f"{name}_samples"]:
            raise ValueError(f"The {name} samples differ from the frozen protocol")
    return train, validation


def start_model(protocol: dict, strategy: str, seed: int, model_config):
    if strategy == "scratch":
        return build_model(model_config, seed)
    return general_model(protocol).model.train()


def run_one(run: Path, strategy: str, seed: int, place=(1, 1), dashboard=None) -> dict:
    """Train or resume one run. A completed run is returned unchanged."""
    protocol = load(run)
    plan, name = plan_of(protocol), run_name(strategy, seed)
    if strategy not in STRATEGIES or seed not in plan.seeds:
        raise ValueError(f"{name} is not part of the frozen protocol")
    folder = run / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    status = read_status(folder)
    if status["state"] == "completed":
        return io.read(folder / "metrics.json")
    if software()["source_sha256"] != protocol["software"]["source_sha256"]:
        log.warning("The program changed since the protocol was frozen")
    device = select_device(protocol["device"]).device
    state = dict(epoch=status["epoch"])
    dashboard = dashboard or Dashboard()
    sampler = GpuSampler(device.type == "cuda")
    try:
        with reproducible(seed, True), full_float32():
            result = _fit(
                protocol,
                folder,
                strategy,
                seed,
                device,
                sampler,
                dashboard,
                state,
                place,
            )
        write_status(folder, "completed", plan.epochs)
        return result
    except KeyboardInterrupt:
        write_status(folder, "interrupted", state["epoch"], "Stopped by the user")
        raise
    except Exception as exc:
        write_status(folder, "failed", state["epoch"], f"{type(exc).__name__}: {exc}")
        raise
    finally:
        sampler.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _write_history(folder: Path, history: list[dict]) -> None:
    flat = [{k: v for k, v in row.items() if k not in LARGE} for row in history]
    io.write_csv(folder / "history.csv", flat)
    io.write(folder / "history.json", history)


def _fit(protocol, folder, strategy, seed, device, sampler, dashboard, state, place):
    plan = plan_of(protocol)
    train, validation = open_parts(protocol, seed)
    normal = protocol["strategies"][strategy]["normalization"]
    contract = dict(dataset=protocol["dataset"], normalization=normal)
    source = general_model(protocol) if strategy == "fine_tune" else None
    config = plan.config(
        strategy, seed, source.model.config if source else None, protocol["device"]
    )
    model = start_model(protocol, strategy, seed, config.model).to(device)
    initial = state_fingerprint(model.state_dict())
    optimizer, scheduler, groups = build_optimizer(model, config.training)
    history, best, last = [], None, folder / "last.pt"
    if last.is_file():
        saved = load_checkpoint(last, kind="trained", **contract)
        record = saved.data["training"]
        if (
            saved.config != config
            or record["protocol"] != protocol["fingerprint"]
            or record["name"] != folder.name
        ):
            raise ValueError("Checkpoint belongs to a different experiment")
        model.load_state_dict(saved.model.state_dict())
        optimizer.load_state_dict(saved.data["optimizer"])
        scheduler.load_state_dict(saved.data["scheduler"])
        history = record["history"]
        best = max(history, key=selection_key)
        _write_history(folder, history)
    state["epoch"] = len(history)
    text = yaml.safe_dump(
        dict(
            strategy=strategy,
            config=config.to_dict(),
            augmentation=protocol["augmentation"],
            optimizer_groups=groups,
            initial_fingerprint=initial,
            protocol=protocol["fingerprint"],
            **contract,
            environment=environment() | dict(torch=str(torch.__version__)),
            software=software(),
        ),
        sort_keys=False,
    )
    io.atomic(folder / "config.yaml", text.encode("utf8"))
    write_status(folder, "running", state["epoch"])
    pin = device.type == "cuda"
    data = Squares(train, normal)
    order = ClassAware(train.rows, seed, plan)
    # 93 cached squares need no worker processes and no worker start on Windows.
    loader = DataLoader(data, plan.batch_size, sampler=order, pin_memory=pin)
    checker = DataLoader(Squares(validation, normal), 64, pin_memory=pin)
    dashboard.start(folder.name, *place, config, len(history))
    for epoch in range(len(history) + 1, plan.epochs + 1):
        check_disk(folder)
        row = _epoch(
            model, optimizer, scheduler, loader, checker, config, device, epoch
        )
        row.update(sampler.take())
        history.append(row)
        is_best = best is None or selection_key(row) > selection_key(best)
        best = row if is_best else best
        record = dict(
            name=folder.name,
            strategy=strategy,
            protocol=protocol["fingerprint"],
            initial_fingerprint=initial,
            model_fingerprint=state_fingerprint(model.state_dict()),
            best_epoch=best["epoch"],
            history=history,
        )
        common = dict(
            kind="trained", epoch=epoch, metrics=row, training=record, **contract
        )
        # Best first, as in Phase 7: an interruption repeats this epoch exactly.
        if is_best:
            save_checkpoint(folder / "best.pt", model, config, **common)
        save_checkpoint(
            last,
            model,
            config,
            optimizer=optimizer,
            scheduler=scheduler,
            include_random_state=True,
            **common,
        )
        state["epoch"] = epoch
        _write_history(folder, history)
        write_status(folder, "running", epoch)
        dashboard.epoch(row, best)
    return _finish(
        protocol, folder, strategy, seed, device, contract, checker, history, initial
    )


def _epoch(model, optimizer, scheduler, loader, checker, config, device, epoch):
    start, gpu = perf_counter(), device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    seed = config.experiment.seed
    torch.manual_seed(stream_seed(seed, "training", epoch))
    loader.sampler.epoch = epoch
    loader.dataset.source.set_epoch(epoch)
    loader.dataset.swaps.clear()
    rate = optimizer.param_groups[0]["lr"]
    fit = train_epoch(model, loader, optimizer, config, device)
    scheduler.step()
    out = evaluate(model, checker, device)
    scores = summarize(confusion_matrix(out["labels"], out["logits"].argmax(1).numpy()))
    right = out["logits"].argmax(1).numpy() == out["labels"]
    pieces = out["labels"] > 0
    indices = fit["trace"][:, 0]
    counts = rejection_counts(fit["trace"], fit["labels"])
    attempts = sum(c["attempts"] for c in counts.values())
    rejected = sum(c["rejected_attempts"] for c in counts.values())
    row = dict(
        epoch=epoch,
        learning_rate=rate,
        train_loss=fit["loss"],
        val_loss=out["loss"],
        train_accuracy=fit["accuracy"],
        val_accuracy=scores["accuracy"],
        val_occupied_accuracy=float(right[pieces].mean()),
        val_empty_accuracy=float(right[~pieces].mean()),
        val_macro_f1=scores["macro_f1"],
        gradient_norm_mean=fit["gradient_norm_mean"],
        gradient_norm_min=fit["gradient_norm_min"],
        gradient_norm_max=fit["gradient_norm_max"],
        train_samples=fit["samples"],
        train_batches=fit["batches"],
        train_seconds=fit["seconds"],
        val_seconds=out["seconds"],
        train_images_s=fit["samples"] / fit["seconds"],
        gpu_allocated_mib=torch.cuda.memory_allocated() / MIB if gpu else None,
        gpu_peak_mib=torch.cuda.max_memory_allocated() / MIB if gpu else None,
        gpu_reserved_mib=torch.cuda.memory_reserved() / MIB if gpu else None,
        parent_rss_mib=process_memory()["parent_rss_mib"],
        rejection_rate=rejected / max(attempts, 1),
        fallback_views=sum(c["fallback"] for c in counts.values()),
        rejections=counts,
        swaps=dict(loader.dataset.swaps),
        val_class_recall={c["class_name"]: c["recall"] for c in scores["classes"]},
        order_sha256=sha256(np.ascontiguousarray(indices).tobytes()).hexdigest(),
    )
    row["epoch_seconds"] = perf_counter() - start
    return row


def _finish(
    protocol, folder, strategy, seed, device, contract, checker, history, initial
):
    """Reload both checkpoints and score them again instead of trusting history."""
    train, _ = open_parts(protocol, seed)
    train.augmentation = None
    clean = DataLoader(Squares(train, contract["normalization"]), 64)
    results = {}
    for name in ("best", "last"):
        saved = load_checkpoint(
            folder / f"{name}.pt", device, kind="trained", **contract
        )
        out = evaluate(saved.model, checker, device)
        found = out["logits"].argmax(1).numpy()
        matrix = confusion_matrix(out["labels"], found)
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
            validation_errors=int((found != out["labels"]).sum()),
            confusion=matrix.tolist(),
            clean_train_accuracy=float(hits.mean()),
            model_fingerprint=state_fingerprint(saved.model.state_dict()),
            file_sha256=file_sha256(folder / f"{name}.pt"),
        )
    report = dict(
        name=folder.name,
        strategy=strategy,
        seed=seed,
        protocol=protocol["fingerprint"],
        initial_fingerprint=initial,
        epochs=len(history),
        training_seconds=sum(r["epoch_seconds"] for r in history),
        gpu_peak_mib=max((r["gpu_peak_mib"] or 0) for r in history) or None,
        rejection_rate=float(np.mean([r["rejection_rate"] for r in history])),
        **results,
    )
    io.write(folder / "metrics.json", report)
    return report


def run_all(run: Path) -> list[dict]:
    """Sequential under one lock. Finished runs are not repeated."""
    plan = plan_of(load(run))
    jobs = [(s, n) for s in STRATEGIES for n in plan.seeds]
    dashboard = Dashboard()
    with training_lock(run.parent):
        return [
            run_one(run, strategy, seed, (i, len(jobs)), dashboard)
            for i, (strategy, seed) in enumerate(jobs, 1)
        ]
