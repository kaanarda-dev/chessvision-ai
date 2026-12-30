"""Find Stockfish, or install one pinned official release outside of Git."""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from chessvision.dataset.manifest import default_root

VERSION = "sf_19"
URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_19/stockfish-windows-x86-64-universal.zip"
)
# Published next to the file by the GitHub release API.
SHA256 = "3c8bf1f9ea66a09350a40df4f632288285ac206d99f33ab5842c408fc30b48a7"
EXECUTABLE = "stockfish-windows-x86-64-universal.exe"
MEMBERS = (EXECUTABLE, "Copying.txt", "AUTHORS", "README.md", "CITATION.cff")


class NotInstalled(FileNotFoundError):
    """There is no engine. Everything else keeps working."""


@dataclass(frozen=True)
class Installation:
    path: Path
    release: str  # "sf_19", or how the file was found.
    sha256: str | None = None  # Of the program, written by the installer.


def folder() -> Path:
    return default_root().parent / "engines" / "stockfish"


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def find(configured: str | None = None, root: Path | None = None) -> Installation:
    """Configured file, then the local installation, then the search path."""
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise NotInstalled("engine.path in config.yaml is not a file")
        return Installation(path, "configured")
    for note in sorted((root or folder()).glob("*/install.json"), reverse=True):
        try:
            data = json.loads(note.read_text(encoding="utf-8"))
            path = note.parent / Path(data["executable"]).name
            found = Installation(path, data["release"], data["executable_sha256"])
        except (ValueError, KeyError, TypeError):
            continue  # A damaged note is no installation.
        if path.is_file():
            return found
    if name := shutil.which("stockfish"):
        return Installation(Path(name), "search path")
    raise NotInstalled(
        "Stockfish is not installed. Run: python -m chessvision engine --install"
    )


def _download(target: Path) -> None:
    request = urllib.request.Request(URL, headers={"User-Agent": "python"})
    with urllib.request.urlopen(request, timeout=60) as source:
        with target.open("wb") as out:
            shutil.copyfileobj(source, out, 1 << 20)


def install(root: Path | None = None, archive: Path | None = None) -> Installation:
    """Checks the published digest before anything is unpacked."""
    place = (root or folder()) / VERSION
    note = place / "install.json"
    if note.is_file():
        try:
            return find(root=root)
        except NotInstalled:
            pass  # Incomplete, written again below.
    with TemporaryDirectory() as temporary:
        if archive is None:
            archive = Path(temporary) / "stockfish.zip"
            _download(archive)
        if (found := digest(archive)) != SHA256:
            raise ValueError(f"The archive has the wrong SHA-256: {found}")
        place.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            for name in MEMBERS:
                with source.open(f"stockfish/{name}") as data:
                    with (place / name).open("wb") as out:
                        shutil.copyfileobj(data, out, 1 << 20)
    data = dict(
        release=VERSION,
        source=URL,
        archive_sha256=SHA256,
        executable=EXECUTABLE,
        executable_sha256=digest(place / EXECUTABLE),
        license="GPL-3.0, see Copying.txt",
    )
    note.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return find(root=root)
