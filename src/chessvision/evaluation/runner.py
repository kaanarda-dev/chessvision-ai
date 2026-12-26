"""Run every model on every domain and store raw outputs with their metrics."""

from datetime import datetime
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.classes import CLASSES

from .generation import DOMAINS, SEED, load, open_frozen
from .metrics import evaluate
from .uncertainty import bootstrap

RULES = dict(
    primary_metric="occupied_accuracy",
    secondary_metrics=["macro_f1", "exact_accuracy", "ece"],
    cluster="source position (one per game)",
    intervals="95 percent percentile bootstrap, paired over models and domains",
    limits="One training seed per model. No model or setting is chosen from this.",
)


def result_folder(output: Path, dataset: Path, run: Path, keys) -> Path:
    planned = io.read(run / "run.json")["planned"]
    suffix = "" if list(keys) == planned else "_" + "".join(keys)
    return output / "results" / f"{dataset.name}__{run.name}{suffix}"


def prediction_rows(boards, labels, probabilities, losses) -> list[dict]:
    names = [c.name for c in CLASSES]
    rows = []
    order = np.argsort(-probabilities, -1, kind="stable")
    for i, b in enumerate(boards):
        flip = 56 if b["recipe"]["orientation"] == "white" else 7
        for j in range(64):
            square = j ^ flip
            p, y = probabilities[i, j], int(labels[i, j])
            first, second = int(order[i, j, 0]), int(order[i, j, 1])
            coordinate = "abcdefgh"[square % 8] + str(square // 8 + 1)
            rows.append(
                dict(
                    sample_id=f"{b['board_id']}_{coordinate}",
                    board_id=b["board_id"],
                    pair_id=b["pair_id"],
                    position_id=b["position_id"],
                    index=j,
                    coordinate=coordinate,
                    style=b["recipe"]["style"],
                    theme=b["recipe"]["theme"],
                    true=names[y],
                    predicted=names[first],
                    correct=int(first == y),
                    probability=float(p[first]),
                    second=names[second],
                    second_probability=float(p[second]),
                    true_probability=float(p[y]),
                    loss=float(losses[i, j]),
                )
            )
    return rows


def run(
    dataset: Path,
    training_run: Path,
    keys,
    output: Path,
    *,
    device="auto",
    batch_size=512,
    seed=SEED,
    show=print,
) -> tuple[Path, bool]:
    """Measure once per dataset and run. A finished result is returned as is."""
    from chessvision.ml.core.device import environment
    from chessvision.ml.generalization import (
        predict,
        probabilities,
        select_device,
        verify,
    )
    from chessvision.ml.training.experiment import software

    folder = result_folder(output, dataset, training_run, keys)
    if (folder / "complete.json").is_file():
        return folder, False
    frozen = open_frozen(dataset)
    target = select_device(device).device
    # All checkpoints are checked before the first prediction is made.
    models = {key: verify(training_run, key, target) for key in keys}
    io.write(
        folder / "protocol.json",
        dict(
            created=datetime.now().isoformat(timespec="seconds"),
            dataset=frozen["version"],
            dataset_path=str(dataset),
            dataset_signature=frozen["signature"],
            dataset_frozen_at=frozen["frozen_at"],
            artwork_sha256=frozen["artwork_sha256"],
            training_run=training_run.name,
            models={k: m.record for k, m in models.items()},
            rules=RULES,
            seed=seed,
            batch_size=batch_size,
            device=str(target),
            software=software(),
            environment=environment(),
        ),
    )
    metrics, cells = {}, {key: {} for key in keys}
    for domain in DOMAINS:
        images, labels, boards = load(dataset, domain)
        for key, found in models.items():
            logits = predict(found, images, target, batch_size)
            p, losses = probabilities(logits, labels)
            np.savez_compressed(
                folder / f"{key}_{domain}.npz",
                logits=logits,
                labels=labels,
                board_ids=np.array([b["board_id"] for b in boards]),
            )
            io.write_csv(
                folder / f"predictions_{key}_{domain}.csv",
                prediction_rows(boards, labels, p, losses),
            )
            metrics[f"{key}/{domain}"] = evaluate(labels, p, losses)
            cells[key][domain] = (labels, p)
            m = metrics[f"{key}/{domain}"]
            show(
                f"{domain} {key}: dolu kare "
                f"{m['squares']['occupied_accuracy']:.4f}, tam tahta "
                f"{m['boards']['exact_accuracy']:.4f}"
            )
    io.write(folder / "metrics.json", metrics)
    io.write(folder / "uncertainty.json", bootstrap(cells, seed))
    # Written last: its presence means that all combinations are complete.
    io.write(
        folder / "complete.json",
        dict(
            finished=datetime.now().isoformat(timespec="seconds"),
            combinations=len(metrics),
        ),
    )
    return folder, True
