"""The specialist baseline with untrained Phase 7 style checkpoints."""

import pytest

pytest.importorskip("torch")

from specialist_fixture import add  # noqa: E402
from test_generalization import write_run  # noqa: E402

from chessvision.specialist import baseline  # noqa: E402
from chessvision.specialist.positions import plan  # noqa: E402
from chessvision.specialist.store import Store  # noqa: E402


def test_general_model_is_measured_unchanged(tmp_path):
    run = write_run(tmp_path / "experiments")
    before = {p: p.read_bytes() for p in run.rglob("*.pt")}
    store = Store(tmp_path / "specialist")
    session = store.open_session()
    for row in plan()[1:5]:
        add(store, session, row)
    result = baseline.compare(store, device="cpu", checkpoint=str(run))
    model = result["methods"]["general_model_c"]
    assert result["split"] == "validation" and model["model"]["experiment"] == "C"
    assert model["boards"] == 1 and 0 <= model["square_accuracy"] <= 1
    assert model["latency_ms_per_board"] > 0
    assert before == {p: p.read_bytes() for p in run.rglob("*.pt")}
