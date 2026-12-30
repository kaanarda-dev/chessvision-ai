"""Selection by the frozen rule, from validation results only. No PyTorch."""

from datetime import datetime
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.specialist.matching import select_method
from chessvision.specialist.training_data import SpecialistData

from .protocol import STRATEGIES, digest, load, plan_of, run_name


def arrays(data: SpecialistData) -> tuple[np.ndarray, np.ndarray]:
    labels = np.array([r["class_id"] for r in data.rows], np.int64)
    return np.stack([data.original(i) for i in range(len(data))]), labels


def choose(results: dict[str, list[dict]]) -> dict:
    """Pure function of the validation numbers of every run."""

    def key(r):
        v = r["best"]["validation"]
        return v["macro_f1"], -r["best"]["validation_loss"], v["accuracy"], -r["seed"]

    strategies = {}
    for name, runs in results.items():
        f1 = [r["best"]["validation"]["macro_f1"] for r in runs]
        loss = [r["best"]["validation_loss"] for r in runs]
        strategies[name] = dict(
            representative=max(runs, key=key)["name"],
            mean_macro_f1=float(np.mean(f1)),
            std_macro_f1=float(np.std(f1)),
            mean_loss=float(np.mean(loss)),
            std_loss=float(np.std(loss)),
            seeds=[r["seed"] for r in runs],
        )
    primary = max(
        strategies,
        key=lambda s: (
            strategies[s]["mean_macro_f1"],
            -strategies[s]["mean_loss"],
            s == "fine_tune",
        ),
    )
    return dict(strategies=strategies, primary_strategy=primary)


def freeze(run: Path) -> dict:
    """Write the selection once. Later calls return the stored one."""
    path = run / "selection.json"
    protocol = load(run)
    if path.is_file():
        return read(run)
    plan = plan_of(protocol)
    results: dict[str, list[dict]] = {s: [] for s in STRATEGIES}
    checkpoints = {}
    for strategy in STRATEGIES:
        for seed in plan.seeds:
            name = run_name(strategy, seed)
            file = run / "runs" / name / "metrics.json"
            if not file.is_file():
                raise ValueError(f"Finish {name} before the selection")
            found = io.read(file)
            if found["protocol"] != protocol["fingerprint"]:
                raise ValueError(f"{name} belongs to a different protocol")
            if found["epochs"] != plan.epochs:
                raise ValueError(f"{name} has {found['epochs']} epochs")
            results[strategy].append(found)
            checkpoints[name] = {
                k: found["best"][k]
                for k in ("epoch", "model_fingerprint", "file_sha256")
            }
    export = Path(protocol["export"])
    train, train_labels = arrays(SpecialistData(export, "train"))
    validation, labels = arrays(SpecialistData(export, "validation"))
    chosen = choose(results)
    selection = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        protocol=protocol["fingerprint"],
        **chosen,
        primary=chosen["strategies"][chosen["primary_strategy"]]["representative"],
        checkpoints=checkpoints,
        template=select_method(train, train_labels, validation, labels),
        evidence="one validation board with 64 squares, no final board was opened",
    )
    selection["fingerprint"] = digest(selection)
    io.write(path, selection)
    return selection


def read(run: Path) -> dict:
    if not (run / "selection.json").is_file():
        raise ValueError("The selection is not frozen yet")
    selection = io.read(run / "selection.json")
    body = {k: v for k, v in selection.items() if k != "fingerprint"}
    if digest(body) != selection["fingerprint"]:
        raise ValueError("The frozen selection was changed")
    if selection["protocol"] != load(run)["fingerprint"]:
        raise ValueError("The selection belongs to a different protocol")
    return selection
