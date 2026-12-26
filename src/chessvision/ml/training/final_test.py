"""One measurement of the reserved test split with the already selected model."""

from datetime import datetime
from math import sqrt
from pathlib import Path

import matplotlib
import numpy as np

from chessvision.dataset import manifest as io

from ..core.checkpoints import dataset_info, load_checkpoint
from ..core.device import environment, full_float32, select_device
from ..core.reproducibility import experiment as reproducible
from ..data.dataloader import close_loader, make_loader
from ..data.torch_dataset import open_split
from .analysis import NAMES, breakdown, collect, error_groups, prediction_rows, turkish
from .experiment import EXPERIMENTS, software, state_fingerprint
from .metrics import confusion_matrix, summarize
from .reporting import (
    GALLERIES,
    STYLE,
    _table,
    confusion_plots,
    galleries,
    pct,
    tr,
)
from .trainer import evaluate

FOLDER = "final_test"


def wilson(hits: int, total: int, z: float = 1.96) -> list[float]:
    """95 percent interval. Assumes independent squares, so it is optimistic."""
    p = hits / total
    center = p + z * z / (2 * total)
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return [max(0.0, (center - half) / scale), min(1.0, (center + half) / scale)]


def run_final_test(run: Path, key: str, device: str = "auto") -> tuple[dict, bool]:
    """Measure once. A finished measurement is returned and never repeated."""
    folder = run / FOLDER
    if (folder / "result.json").is_file():
        return io.read(folder / "result.json"), False
    found = collect(run)
    if set(found["experiments"]) != set(found["info"]["planned"]):
        raise ValueError("Finish every planned experiment before the final test")
    if key != found["candidate"]:
        raise ValueError(f"The selection rule chose {found['candidate']}, not {key}")
    item, info = found["experiments"][key], found["info"]
    selected = item["metrics"]["best"]
    contract = dict(dataset=info["dataset"], normalization=info["normalization"])
    target = select_device(device).device
    saved = load_checkpoint(
        run / EXPERIMENTS[key].folder / "best.pt", target, kind="trained", **contract
    )
    fingerprint = state_fingerprint(saved.model.state_dict())
    if fingerprint != selected["model_fingerprint"]:
        raise ValueError("The checkpoint is not the model that was selected")
    # The plan is on disk before the first test pixel is read.
    if not (folder / "protocol.json").is_file():
        io.write(
            folder / "protocol.json",
            dict(
                created=datetime.now().isoformat(timespec="seconds"),
                run_id=info["run_id"],
                experiment=key,
                epoch=saved.data["epoch"],
                model_fingerprint=fingerprint,
                split="test",
                primary_metric="macro_f1",
                rule="One model, one measurement, no change afterwards",
            ),
        )
    config = saved.config
    if config.device.tf32:
        raise ValueError("The selected model was not trained in full float32")
    data = open_split(
        Path(info["dataset_path"]),
        "test",
        output=Path(info["audit"]) if info["audit"] else None,
        seed=config.experiment.seed,
        final_evaluation=True,
    )
    if dataset_info(data.source) != (info["dataset"], info["normalization"]):
        raise ValueError("Dataset or normalization differs from this run")
    loader = make_loader(data, config.data.batch_size, 0, device=target)
    try:
        with (
            reproducible(config.experiment.seed, config.experiment.deterministic),
            full_float32(),
        ):
            out = evaluate(saved.model, loader, target)
    finally:
        close_loader(loader)
    matrix = confusion_matrix(out["labels"], out["logits"].argmax(1).numpy())
    scores = summarize(matrix)
    predictions = prediction_rows(data.source, data.source.order(0), out)
    boards = {r["sample_id"]: r["board_id"] for r in data.source.rows}
    wrong = [r for r in predictions if not r["correct"]]
    hits = scores["samples"] - len(wrong)
    result = dict(
        measured=datetime.now().isoformat(timespec="seconds"),
        run_id=info["run_id"],
        split="test",
        experiment=key,
        epoch=saved.data["epoch"],
        model_fingerprint=fingerprint,
        dataset=info["dataset"],
        loss=out["loss"],
        scores=scores,
        accuracy_interval_95=wilson(hits, scores["samples"]),
        errors=len(wrong),
        boards=len(set(boards.values())),
        boards_with_errors=len({boards[r["sample_id"]] for r in wrong}),
        lowest_probability=min(r["probability"] for r in predictions),
        confusion=matrix.tolist(),
        themes=breakdown(predictions, "theme"),
        styles=breakdown(predictions, "style"),
        error_groups={k: len(v) for k, v in error_groups(predictions).items()},
        validation=dict(
            loss=selected["validation_loss"],
            accuracy=selected["validation"]["accuracy"],
            macro_f1=selected["validation"]["macro_f1"],
        ),
        device=str(target),
        software=software(),
        environment=environment(),
    )
    io.write_csv(folder / "test_predictions.csv", predictions)
    # Written last: its presence means that the measurement is complete.
    io.write(folder / "result.json", result)
    with matplotlib.rc_context(STYLE):
        title = f"Test, deney {key} ({item['spec'].augmentation.upper()})"
        confusion_plots(np.array(matrix), title, result["epoch"], folder / "plots")
        shown = dict(spec=item["spec"], predictions=predictions, folder=folder)
        galleries(shown, Path(info["dataset_path"]))
    io.atomic(folder / "report.md", markdown(result).encode("utf8"))
    return result, True


def markdown(r: dict) -> str:
    s, v = r["scores"], r["validation"]
    low, high = r["accuracy_interval_95"]
    groups = (("white", "Beyaz taş"), ("black", "Siyah taş"), ("empty", "Boş"))
    parts = [
        "# Faz 8.1 bağımsız test raporu",
        f"Çalışma `{r['run_id']}`, deney {r['experiment']}, epoch {r['epoch']}. "
        "Test bölümü bir kez ölçüldü. Kareler sentetiktir ve eğitimle aynı üretim "
        "planından gelir. Bu sonuç gerçek ekran başarısı değildir.",
        _table(
            ["Ölçüt", "Doğrulama", "Test"],
            [
                ["Doğruluk", pct(v["accuracy"]), pct(s["accuracy"])],
                ["Makro F1", tr(v["macro_f1"], 5), tr(s["macro_f1"], 5)],
                ["Kayıp", tr(v["loss"], 6), tr(r["loss"], 6)],
            ],
        ),
        f"- Hatalı kare: {r['errors']} / {s['samples']}\n"
        f"- Doğruluk için %95 Wilson aralığı: {pct(low)} – {pct(high)} "
        "(kareler bağımsız sayılır)\n"
        f"- Hata içeren tahta: {r['boards_with_errors']} / {r['boards']}\n"
        f"- En düşük birinci sınıf olasılığı: {tr(r['lowest_probability'])}",
        "## Sınıflar\n\n"
        + _table(
            ["Sınıf", "Precision", "Recall", "F1", "Kare", "Kaçırılan"],
            [
                [
                    turkish(n),
                    *(tr(c[k], 3) for k in ("precision", "recall", "f1")),
                    c["support"],
                    c["missed"],
                ]
                for n, c in zip(NAMES, s["classes"], strict=True)
            ],
        ),
        "## Renk grupları\n\n"
        + _table(
            ["Grup", "Recall", "Hata"],
            [
                [t, pct(s["groups"][g]["recall"]), s["groups"][g]["errors"]]
                for g, t in groups
            ],
        ),
        *(
            f"## {title}\n\n"
            + _table(
                ["Değer", "Kare", "Hata", "Doğruluk"],
                [
                    [x["value"], x["samples"], x["errors"], pct(x["accuracy"])]
                    for x in r[key]
                ],
            )
            for key, title in (("themes", "Temalar"), ("styles", "Taş stilleri"))
        ),
        "## Hata grupları\n\n"
        + _table(
            ["Grup", "Kare"], [[GALLERIES[k], n] for k, n in r["error_groups"].items()]
        ),
    ]
    return "\n\n".join(parts) + "\n"
