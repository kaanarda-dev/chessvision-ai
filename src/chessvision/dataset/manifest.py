"""Portable UTF-8 manifests and atomic file replacement for generated outputs."""

import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from chessvision.processing.image_converter import Image


def default_root() -> Path:
    root = Path.cwd()
    if "LOCALAPPDATA" in os.environ and any(
        part.lower().startswith("onedrive") for part in root.parts
    ):
        return Path(os.environ["LOCALAPPDATA"]) / "ChessVision" / "datasets"
    return root / "data" / "datasets"


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def write(path: Path, obj: object) -> None:
    atomic(
        path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False).encode()
    )


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def write_rows(path: Path, records: list[dict]) -> None:
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf8", newline="") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def write_csv(path: Path, records: list[dict]) -> None:
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf8", newline="") as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    temp.replace(path)


def save_image(path: Path, bgr: Image) -> None:
    ok, encoded = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise OSError("PNG encoding failed")
    atomic(path, encoded.tobytes())


def image(path: Path) -> Image:
    raw = path.read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n") or not raw.endswith(
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    ):
        raise ValueError("Invalid PNG")
    result = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if result is None or result.dtype != np.uint8 or result.shape != (64, 64, 3):
        raise ValueError("Unreadable PNG, alpha, or incorrect dimensions/type")
    return result


def sample_path(root: Path, row: dict) -> Path:
    path = root / row["path"]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Sample outside dataset")
    return path
