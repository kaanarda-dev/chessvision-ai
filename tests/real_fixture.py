"""Archives made from the project's own artwork. No real screenshot is used."""

import zipfile

import chess
import cv2
import numpy as np

from chessvision.dataset.board_renderer import render
from chessvision.dataset.classes import category
from chessvision.dataset.models import Recipe
from chessvision.evaluation.real import annotation, importer

LABELS = [category(s).name for s in "bqp"] + ["empty"] * 3
LABELS += [category(s).name for s in "NKR"]


def board(theme="garden", style="regent", size=512, fen=annotation.START):
    position = chess.Board(None)
    position.set_board_fen(fen)
    return render(position, Recipe(theme, style, size, "white")).image


def preview(theme="garden", style="regent", pieces=True, unit=64):
    """Nine squares cut from a complete rendered board."""
    fen = "bqp5/8/NKR5/8/8/8/8/8" if pieces else "8/8/8/8/8/8/8/8"
    return board(theme, style, 8 * unit, fen)[: 3 * unit, : 3 * unit]


def png(image) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def archive(path, images: dict) -> None:
    with zipfile.ZipFile(path, "w") as target:
        for name, image in images.items():
            target.writestr(name, png(image))


def framed(image, margin=70):
    """A board inside a plain window. The detector gets no coordinates."""
    h, w = image.shape[:2]
    out = np.full((h + 2 * margin, w + 2 * margin, 3), 45, np.uint8)
    out[margin : margin + h, margin : margin + w] = image
    return out


def archives(folder) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    blank = np.full((512, 512, 3), 120, np.uint8)
    archive(
        folder / importer.ARCHIVES["boards"],
        {
            "tahtalar/Görüntü_1.png": framed(board()),
            "tahtalar/Görüntü_2.png": framed(board("walnut", "facet")),
            # Nothing to detect, so this one must count as a failure.
            "tahtalar/Görüntü_10.png": blank,
        },
    )
    archive(
        folder / importer.ARCHIVES["pieces"],
        {"Taş_1.png": preview(), "Taş_2.png": preview(style="seal")},
    )
    empty = preview(pieces=False)
    archive(
        folder / importer.ARCHIVES["backgrounds"],
        {
            "Zemin_1.png": empty,
            "Zemin_2.png": empty,
            "Zemin_3.png": preview("graphite", pieces=False),
        },
    )


def reviewed(root) -> list[dict]:
    """Exact boxes and labels, entered like a person would."""
    records = annotation.propose(root)
    labels = annotation.board_labels(annotation.START, "white")
    for i, row in enumerate(records):
        common = dict(status="accepted", style_id=f"s{i % 2}", theme_id=f"b{i}")
        if row["kind"] == "boards":
            margin = 0 if row["width"] == 512 else 70
            common.update(
                box=[margin, margin, 512, 512],
                labels=labels,
                group="R3 mixed",
                category="full_board",
            )
        else:
            common["box"] = [0, 0, 192, 192]
            common["group"] = "F1"
            if row["kind"] == "pieces":
                marks = list(LABELS)
                if row["id"] == "pieces_02":
                    marks[0] = annotation.AMBIGUOUS
                common.update(labels=marks, category="valid_2d")
            else:
                common["category"] = "flat"
        annotation.review(records, row["id"], "test", **common)
    annotation.save(root, records)
    return records


def dataset(base):
    archives(base / "archives")
    root, missing = importer.import_archives(base / "archives", base / "real")
    assert not missing
    reviewed(root)
    return root


__all__ = ["archive", "archives", "board", "dataset", "framed", "png"]
