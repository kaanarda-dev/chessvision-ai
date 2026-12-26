"""Disposable legal data for ML tests. The pilot is never read here."""

import pytest

pytest.importorskip("torch")

from chessvision.dataset.classes import CLASSES  # noqa: E402
from chessvision.dataset.dataset_builder import build  # noqa: E402
from chessvision.dataset.models import Plan  # noqa: E402
from chessvision.dataset.quality_control import audit  # noqa: E402


@pytest.fixture(scope="session")
def squares(tmp_path_factory):
    """Two training, one validation and one test square per class."""
    base = tmp_path_factory.mktemp("ml")
    plan = Plan(seed=120, resolutions=(512,), quotas={c.name: 4 for c in CLASSES})
    root = build(base / "datasets", plan)
    assert audit(root)["training_ready"]
    return root, base / "audit"
