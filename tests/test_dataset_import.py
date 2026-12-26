"""Manual confirmation is mandatory even for an internally consistent export."""

import chess
import cv2
import pytest

from chessvision.dataset import manifest as io
from chessvision.dataset import real_import
from chessvision.dataset.board_renderer import render
from chessvision.dataset.models import Recipe
from chessvision.grid import GridExtractor
from chessvision.grid.exporter import export_grid


def test_review_gate(tmp_path, monkeypatch):
    rendered = render(chess.Board(), Recipe("birch", "regent", 512, "white"))
    grid = GridExtractor().extract(rendered.image, rendered.box)
    folder = export_grid(grid, tmp_path / "inputs")
    output = tmp_path / "reviews"
    args = (folder, chess.STARTING_FEN, "white", output)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: 27)
    assert real_import.import_export(*args) is None
    assert not output.exists()
    monkeypatch.setattr(cv2, "waitKey", lambda *a: ord("y"))
    path = real_import.import_export(*args)
    assert path.parent.name == "real_reviewed"
    data = io.read(path / "review.json")
    assert len(data["samples"]) == 64 and data["samples"][0]["class_id"] == 10
    with pytest.raises(ValueError):
        real_import.prepare(folder, chess.STARTING_FEN, "black")
    with pytest.raises(ValueError):
        real_import.prepare(folder, "bad", "white")
    (folder / "squares/a1.png").write_bytes((folder / "squares/a2.png").read_bytes())
    with pytest.raises(ValueError, match="mismatch"):
        real_import.prepare(folder, chess.STARTING_FEN, "white")
    (folder / "board.png").write_bytes(b"bad")
    with pytest.raises(ValueError):
        real_import.prepare(folder, chess.STARTING_FEN, "white")
