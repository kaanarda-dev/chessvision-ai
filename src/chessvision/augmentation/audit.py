"""Read-only verification of Phase 4 data, with a separate audit receipt."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from chessvision.dataset import manifest as io
from chessvision.dataset.dataset_builder import plan_at
from chessvision.dataset.quality_control import verify_into


def destination(root: Path, output: Path | None = None) -> Path:
    path = (
        output or io.default_root().parent / "augmentation_runs" / root.name
    ).resolve()
    if path.is_relative_to(root.resolve()) or any(
        (p / "manifests/dataset_config.yaml").exists() or (p / "complete.json").exists()
        for p in (path, *path.parents)
    ):
        raise ValueError("Choose an output directory outside all datasets")
    return path


def signature(root: Path) -> str:
    digest = sha256()
    for rel in (
        "complete.json",
        "manifests/classes.json",
        "manifests/dataset_config.yaml",
        "manifests/samples.jsonl",
        "manifests/samples.csv",
        "manifests/sources.jsonl",
        "reports/generation_statistics.json",
        "reports/leakage_report.json",
        "reports/quality_report.json",
        "reports/summary.json",
        "reports/flags.json",
    ):
        path = root / rel
        if not path.exists() and rel.endswith("flags.json"):
            continue
        with path.open("rb") as stream:
            digest.update(rel.encode())
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def check_status(root: Path) -> dict:
    plan_at(root)
    folder = root / "reports"
    flags = folder / "flags.json"
    if flags.exists() and io.read(flags) != []:
        raise ValueError("Pending review flags")
    old = io.read(folder / "quality_report.json")
    if old["errors"] or (
        not old["training_ready"] and old.get("status") != "Manual review: revalidate"
    ):
        raise ValueError("Unresolved source integrity failure")
    return old


def validate(root: Path, output: Path) -> dict:
    folder = destination(root, output) / "audit"
    receipt = folder / "verification.json"
    io.write(receipt, dict(verified=False))
    old = check_status(root)
    before = signature(root)
    result = verify_into(root, folder)
    io.write(folder / "quality_report.json", result)
    if not result["training_ready"]:
        raise ValueError("Verification failed, see separate audit/quality_report.json")
    original = io.read(root / "reports/summary.json")
    summary = io.read(folder / "summary.json")
    leak = io.read(folder / "leakage_report.json")
    previous = io.read(root / "reports/leakage_report.json")
    if (
        original["version"] != root.name
        or original["counts"] != summary["counts"]
        or original["training_samples"] != summary["training_samples"]
        or any(
            not np.allclose(original[key], summary[key], rtol=0, atol=1e-8)
            for key in ("training_rgb_mean", "training_rgb_std")
        )
        or previous != leak
        or before != signature(root)
    ):
        raise ValueError("Statistics, leakage report or source snapshot changed")
    result = dict(
        verified=True,
        version=root.name,
        signature=before,
        previous_ready=old["training_ready"],
        previous_status=old.get("status"),
        flags=[],
        samples=result["verified_images"],
        splits=summary["counts"]["split"],
        mean=summary["training_rgb_mean"],
        std=summary["training_rgb_std"],
        cross_split=leak["cross_split"],
        near_cross_split=leak["near_cross_split"],
    )
    io.write(receipt, result)
    return result


def verified(root: Path, output: Path) -> dict:
    check_status(root)
    path = destination(root, output) / "audit/verification.json"
    if not path.exists():
        return validate(root, output)
    info = io.read(path)
    if (
        not info["verified"]
        or info["version"] != root.name
        or info["signature"] != signature(root)
    ):
        raise ValueError("Missing or stale verification. Run augment validate.")
    return info
