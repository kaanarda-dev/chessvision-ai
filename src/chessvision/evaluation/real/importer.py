"""Safe extraction of local archives into a separate versioned folder."""

import stat
import unicodedata
import zipfile
from datetime import datetime
from hashlib import sha256
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from chessvision.dataset import manifest as io

from ..generation import default_evaluations

VERSION = "real_v1"
ARCHIVES = dict(
    boards="gptistek.zip", pieces="taşlar.zip", backgrounds="Backgrounds.zip"
)
MAX_FILES, MAX_BYTES = 500, 200 * 2**20
RESERVED = {"con", "prn", "aux", "nul"} | {
    f"{n}{i}" for n in ("com", "lpt") for i in range(1, 10)
}


def default_external() -> Path:
    return io.default_root().parent / "external_data"


def default_real() -> Path:
    return default_evaluations() / "real"


def member_name(info: zipfile.ZipInfo) -> str:
    """Archives without the UTF-8 flag may still hold Turkish names."""
    name = info.filename
    if not info.flag_bits & 0x800:
        try:
            raw = name.encode("cp437")
        except UnicodeEncodeError:
            raw = b""
        for encoding in ("utf-8", "cp857"):
            try:
                name = raw.decode(encoding) or name
                break
            except UnicodeDecodeError:
                continue
    return unicodedata.normalize("NFC", name)


def checked_path(name: str) -> PurePosixPath:
    """Reject absolute paths, parent references, drives and device names."""
    path = PurePosixPath(name)
    if (
        not name
        or name.startswith("/")
        or any(c in name for c in '\\:*?"<>|')
        or any(ord(c) < 32 for c in name)
        or any(
            p in ("", ".", "..")
            or p != p.rstrip(". ")
            or p.split(".")[0].lower() in RESERVED
            for p in name.rstrip("/").split("/")
        )
    ):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path


def read_image(path: Path) -> np.ndarray:
    """BGR pixels from a path that may contain any Unicode character."""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path.name}")
    return image


def extract(archive: Path, target: Path) -> list[dict]:
    """Validate every member before the first byte is written."""
    with zipfile.ZipFile(archive) as source:
        members, seen = [], set()
        for info in source.infolist():
            path = checked_path(member_name(info))
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Links are not allowed: {path}")
            if info.is_dir():
                continue
            if info.flag_bits & 1:
                raise ValueError("Encrypted archives are not supported")
            if path.suffix.lower() != ".png":
                raise ValueError(f"Expected only PNG images: {path}")
            if str(path).casefold() in seen:
                raise ValueError(f"Duplicate archive path: {path}")
            seen.add(str(path).casefold())
            members.append((info, path))
        if len(members) > MAX_FILES or sum(i.file_size for i, _ in members) > MAX_BYTES:
            raise ValueError("Archive is larger than expected")
        rows = []
        for info, path in members:
            data = source.read(info)
            destination = target / path
            if not destination.resolve().is_relative_to(target.resolve()):
                raise ValueError(f"Unsafe archive path: {path}")
            io.atomic(destination, data)
            height, width = read_image(destination).shape[:2]
            rows.append(
                dict(
                    source=str(path),
                    filename=path.name,
                    width=width,
                    height=height,
                    sha256=sha256(data).hexdigest(),
                )
            )
    # Natural order keeps Screenshot_2 before Screenshot_10.
    return sorted(rows, key=lambda r: natural(r["source"]))


def natural(text: str) -> list:
    digits, parts = "", []
    for c in text + "\0":
        if c.isdigit():
            digits += c
            continue
        if digits:
            parts.append((1, int(digits), ""))
            digits = ""
        parts.append((0, 0, c))
    return parts


def import_archives(archives: Path, output: Path) -> tuple[Path, list[str]]:
    """Return the new dataset folder and the archives that were missing."""
    found = {k: archives / name for k, name in ARCHIVES.items()}
    missing = [str(p) for p in found.values() if not p.is_file()]
    present = {k: p for k, p in found.items() if p.is_file()}
    if not present:
        raise ValueError(f"No archive found: {', '.join(missing)}")
    before = {k: sha256(p.read_bytes()).hexdigest() for k, p in present.items()}
    code = sha256("".join(before.values()).encode()).hexdigest()[:8]
    root = output / "datasets" / f"{VERSION}_{code}"
    if (root / "import.json").is_file():
        return root, missing
    images = []
    for kind, path in present.items():
        for row in extract(path, root / "images" / kind):
            images.append(dict(kind=kind, path=f"images/{kind}/{row['source']}", **row))
    if any(sha256(p.read_bytes()).hexdigest() != before[k] for k, p in present.items()):
        raise ValueError("An archive changed during import")
    io.write_rows(root / "images.jsonl", images)
    io.write(
        root / "import.json",
        dict(
            version=root.name,
            imported=datetime.now().isoformat(timespec="seconds"),
            archives={
                k: dict(name=p.name, sha256=before[k]) for k, p in present.items()
            },
            missing=[Path(m).name for m in missing],
            images=len(images),
        ),
    )
    return root, missing


def latest(output: Path, value: str | None = None) -> Path:
    if value:
        for path in (Path(value), output / "datasets" / value):
            if (path / "import.json").is_file():
                return path.resolve()
        raise ValueError(f"Unknown real dataset: {value}")
    found = sorted((output / "datasets").glob("*/import.json"))
    if not found:
        raise ValueError("No imported screenshots. Use --import first")
    return max(found, key=lambda p: p.stat().st_mtime).parent
