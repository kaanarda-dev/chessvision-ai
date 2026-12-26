"""Run folders, experiment definitions, fingerprints and the training lock."""

import json
import os
import platform
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import blake2b, sha256
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import psutil

import chessvision
from chessvision.dataset import manifest as io

from ..core.configuration import MLConfig


@dataclass(frozen=True)
class Experiment:
    key: str
    name: str
    augmentation: str

    @property
    def folder(self) -> str:
        return f"{self.key}_{self.augmentation}"


EXPERIMENTS = {
    e.key: e
    for e in (
        Experiment("A", "baseline_none", "none"),
        Experiment("B", "baseline_light", "light"),
        Experiment("C", "baseline_standard", "standard"),
    )
}
MINIMUM_FREE = 500 * 2**20


def default_experiments() -> Path:
    """Next to the datasets, so outside a synced project folder."""
    return io.default_root().parent / "experiments"


def stream_seed(seed: int, name: str, epoch: int = 0) -> int:
    """Independent named streams. No stream can advance another one."""
    key = json.dumps(["phase7", seed, name, epoch]).encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest()) >> 1


def state_fingerprint(state: dict) -> str:
    """Hash names, types, shapes and exact bytes of a state_dict."""
    digest = sha256()
    for name, tensor in state.items():
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def source_fingerprint() -> str:
    """Identify the exact package sources, also for an uncommitted tree."""
    root = Path(chessvision.__file__).parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def git_revision() -> dict:
    def git(*args):
        return subprocess.run(
            ["git", *args],
            cwd=Path(chessvision.__file__).parent,
            capture_output=True,
            text=True,
            timeout=20,
        )

    try:
        head = git("rev-parse", "HEAD")
        if head.returncode:
            return dict(commit=None, dirty=None)
        status = git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, dirty=None)
    return dict(commit=head.stdout.strip(), dirty=bool(status.stdout.strip()))


def software() -> dict:
    import torch

    return dict(
        chessvision=chessvision.__version__,
        source_sha256=source_fingerprint(),
        git=git_revision(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        platform=platform.platform(),
    )


def with_experiment(config: MLConfig, experiment: Experiment) -> MLConfig:
    """The augmentation profile is the only field an experiment may change."""
    return replace(
        config, data=replace(config.data, augmentation=experiment.augmentation)
    )


def new_run(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = root / f"phase7_{stamp}_{uuid4().hex[:6]}"
    path.mkdir(parents=True)
    return path


def runs(root: Path) -> list[Path]:
    found = [p for p in root.glob("phase7_*") if (p / "run.json").is_file()]
    return sorted(found, key=lambda p: io.read(p / "run.json")["created"])


def find_run(root: Path, name: str | None = None) -> Path:
    if name:
        if Path(name).name != name or not (root / name / "run.json").is_file():
            raise ValueError(f"Unknown run: {name}")
        return root / name
    found = runs(root)
    if not found:
        raise ValueError(f"No Phase 7 run in {root}")
    return found[-1]


def read_status(folder: Path) -> dict:
    path = folder / "status.json"
    return io.read(path) if path.is_file() else dict(state="pending", epoch=0)


def write_status(folder: Path, state: str, epoch: int, message: str = "") -> None:
    io.write(
        folder / "status.json",
        dict(
            state=state,
            epoch=epoch,
            message=message,
            updated=datetime.now().isoformat(timespec="seconds"),
        ),
    )


def check_disk(path: Path, required: int = MINIMUM_FREE) -> int:
    free = shutil.disk_usage(path).free
    if free < required:
        raise OSError(f"Only {free / 2**20:.0f} MiB free, need {required / 2**20:.0f}")
    return free


@contextmanager
def training_lock(root: Path):
    """Refuse a second training process. A lock from a dead process is replaced."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training.lock"
    me = psutil.Process()
    content = json.dumps(dict(pid=me.pid, started=me.create_time()))
    for _ in range(2):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                owner = json.loads(path.read_text())
                other = psutil.Process(owner["pid"])
                alive = abs(other.create_time() - owner["started"]) < 1
            except (psutil.Error, ValueError, KeyError):
                alive = False
            if alive:
                message = f"Training already runs in process {owner['pid']}"
                raise ValueError(message) from None
            path.unlink(missing_ok=True)
    else:
        raise ValueError("Could not acquire the training lock")
    with os.fdopen(handle, "w") as stream:
        stream.write(content)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
