"""The Studio without a real window, a real desktop or real dialogs."""

import cv2
import numpy as np
import pytest
from specialist_fixture import screenshot

from chessvision.capture.monitor_manager import Region
from chessvision.specialist import desktop as desk
from chessvision.specialist import studio as module
from chessvision.specialist.cli import main
from chessvision.specialist.positions import plan, write_plan
from chessvision.specialist.store import Store
from chessvision.specialist.studio import VIEW, Studio, key_name

PLAN = {r["id"]: r for r in plan()}


class Desktop:
    """Counts every picture, so that an unwanted capture is visible."""

    def __init__(self):
        self.region, self.pictures = None, 0
        self.image = screenshot(PLAN["start_01"]["fen"])[0]
        self.monitor = type("M", (), dict(bounds=Region(0, 0, 800, 600)))()

    def whole(self):
        self.pictures += 1
        return np.full((600, 800, 3), 70, np.uint8)

    def choose(self, region):
        self.region = region

    def take(self):
        self.pictures += 1
        return self.image.copy()

    def covered(self, window):
        return window[0] == 0


class Dialogs:
    def __init__(self):
        self.path = self.answer = self.chosen = self.copied = None

    def file(self, *_):
        return self.path

    def text(self, *_):
        return self.answer

    def number(self, *_):
        return self.chosen

    def copy(self, text):
        self.copied = text
        return True


@pytest.fixture
def studio(tmp_path):
    store = Store(tmp_path)
    return Studio(store, store.open_session(), Desktop(), Dialogs(), "tester")


def press(studio, *keys):
    for key in keys:
        assert studio.key(key)
        assert studio.draw().shape == (780, 1240, 3)
    return studio.message


def picture(studio, name, **options):
    row = PLAN[name]
    studio.desktop.region = Region(0, 0, 528, 528)
    studio.desktop.image = screenshot(
        row["fen"], row["orientation"], marked=row["highlighted"], **options
    )[0]


def test_opens_ready_and_takes_no_picture(studio):
    assert studio.draw().shape == (780, 1240, 3)
    assert "READY" in studio.message and studio.desktop.pictures == 0
    for key in ("g", "s", "o", "o", "t", "i", "x"):
        press(studio, key)
    assert studio.desktop.pictures == 0


def test_region_then_capture_review_and_accept(studio):
    press(studio, "space")
    assert studio.mode == "region" and studio.desktop.pictures == 1
    x, y = VIEW[:2]
    studio.mouse(cv2.EVENT_LBUTTONDOWN, x + 50, y + 50)
    assert studio.mouse(cv2.EVENT_MOUSEMOVE, x + 200, y + 200)
    studio.draw()
    studio.mouse(cv2.EVENT_LBUTTONUP, x + 400, y + 400)
    assert studio.desktop.region.width > 300 and studio.mode == "main"
    assert studio.image is None
    press(studio, "space", "s")
    assert studio.box == [8, 8, 512, 512] and studio.flags == {}
    assert "Review" in press(studio, "enter")
    press(studio, "v")
    assert "Review" in press(studio, "enter") and studio.store.boards() == []
    assert "Verified" in press(studio, "v")
    assert "Accepted board_0001" in press(studio, "enter")
    row = studio.store.boards()[0]
    assert row["reviewer"] == "tester" and row["category"] == "start"
    assert studio.image is None and studio.stats["boards"] == 1
    # The same picture again is refused with a message.
    assert "Exact duplicate" in press(studio, "space", "v", "v", "enter")
    assert "Withdrew" in press(studio, "u") and studio.store.boards() == []
    assert "Nothing to undo" in press(studio, "u")


def test_every_change_resets_the_review(studio):
    picture(studio, "start_01")
    press(studio, "space", "s", "v", "v")
    assert studio.reviewed == 3
    for key in ("o", "right", "s", "b"):
        press(studio, key)
        assert studio.reviewed == 0
        press(studio, "v", "v", "v")
        assert studio.reviewed == 3


def test_warnings_need_a_second_confirmation(studio):
    picture(studio, "opening_01")
    press(studio, "space", "s")
    assert studio.flags
    assert "look wrong" in press(studio, "v")
    assert "still open" in press(studio, "v") and studio.reviewed == 2
    press(studio, "v")
    assert studio.reviewed == 3
    # Confirming cannot turn another position into a valid board.
    assert "picture and position differ" in press(studio, "enter")
    assert studio.store.boards() == [] and studio.image is not None


def test_label_correction_changes_the_fen(studio):
    picture(studio, "start_01")
    press(studio, "space", "s", "tab")
    assert studio.mode == "edit"
    assert "Click a square" in press(studio, "z")
    scale = studio.scale()
    cell = studio.cells[52].frame_box  # e2
    point = [round((v + 20) * scale) + VIEW[i] for i, v in enumerate(cell[:2])]
    assert studio.mouse(cv2.EVENT_LBUTTONDOWN, *point) and studio.selected == 52
    press(studio, ".")
    assert studio.board.board_fen().endswith("PPPP1PPP/RNBQKBNR")
    assert "e2" in studio.flags
    press(studio, "down")
    assert "NOT legal" in press(studio, ".")
    press(studio, "K", "up", "P", "tab")
    assert studio.mode == "main" and studio.flags == {}
    assert studio.board.board_fen() == PLAN["start_01"]["fen"].split()[0]


def test_planned_positions_and_sides(studio):
    message = press(studio, "t")
    assert "start_01" in message and studio.dialogs.copied == PLAN["start_01"]["fen"]
    for _ in range(21):
        press(studio, "t")
    assert studio.planned["id"] == "black_bottom_01"
    assert studio.orientation == "black"
    picture(studio, "black_bottom_01")
    press(studio, "space", "v", "v", "enter")
    assert studio.store.boards()[0]["category"] == "black_bottom"


def test_highlighted_board_needs_visible_marks(studio):
    for _ in range(27):
        press(studio, "t")
    assert studio.planned["id"] == "highlighted_01"
    row = PLAN["highlighted_01"]
    picture(studio, "highlighted_01")
    marked = studio.desktop.image
    studio.desktop.image = screenshot(row["fen"])[0]
    assert "No marked square" in press(studio, "space", "v", "v", "enter")
    studio.desktop.image = marked
    press(studio, "space")
    assert studio.highlighted == row["highlighted"]
    assert "as highlighted" in press(studio, "v", "v", "enter")


def test_files_and_dialogs(studio, tmp_path):
    dialogs = studio.dialogs
    press(studio, "l", "f", "p")
    assert studio.image is None and studio.board is None
    path = tmp_path / "tahta görüntüsü.png"
    data = cv2.imencode(".png", screenshot(PLAN["start_01"]["fen"])[0])[1].tobytes()
    path.write_bytes(data)
    dialogs.path = path
    press(studio, "l")
    assert studio.raw == data and studio.origin == "file:" + path.name
    dialogs.answer = "8/8/8/8/8/8/8/8 w - - 0 1"
    assert "NOT DONE" in press(studio, "f") and studio.board is None
    dialogs.answer = PLAN["endgame_01"]["fen"]
    press(studio, "f")
    assert studio.board.fen() == PLAN["endgame_01"]["fen"]
    path.write_bytes(b"not a picture")
    assert "Unreadable" in press(studio, "l")


def test_pgn_steps(studio, tmp_path):
    write_plan(tmp_path / "plan")
    studio.dialogs.path = tmp_path / "plan/positions.pgn"
    press(studio, "p")
    assert studio.pgn is None
    studio.dialogs.chosen = 2
    press(studio, "p")
    assert studio.board.fen() == PLAN["opening_01"]["fen"]
    assert studio.game_id == PLAN["opening_01"]["game_id"]
    assert "ply 9 of 10" in press(studio, ",")
    assert studio.game_id == PLAN["opening_01"]["game_id"]
    assert "ply 10 of 10" in press(studio, ".", ".")


def test_reject_category_and_boundaries(studio):
    for key in ("delete", "v", "c", "b", "m", "tab"):
        assert "NOT DONE" in press(studio, key)
    picture(studio, "opening_02")
    press(studio, "space")
    assert "No position" in press(studio, "v")
    press(studio, "b")
    assert studio.source == "grid fit"
    press(studio, "b")
    assert studio.source == "full image" and studio.box == [0, 0, 528, 528]
    press(studio, "m")
    x, y, scale = VIEW[0], VIEW[1], studio.scale()
    studio.mouse(cv2.EVENT_LBUTTONDOWN, x + round(8 * scale), y + round(8 * scale))
    end = round(519 * scale)
    studio.mouse(cv2.EVENT_LBUTTONUP, x + end, y + end)
    assert studio.source == "manual" and abs(studio.box[2] - 512) < 4
    press(studio, "left", "up", "+", "-", "m", "escape")
    press(studio, "s", "c")
    assert studio.category == "opening"
    for _ in range(40):
        studio.key("left")
    assert "not usable" in press(studio, "v")
    assert "rejected" in press(studio, "delete")
    assert studio.stats["rejected"] == 1 and studio.store.boards() == []


def test_capture_without_a_frame_is_refused(studio):
    picture(studio, "start_01")
    studio.desktop.image = studio.desktop.image[8:-8, 8:-8]
    message = press(studio, "space", "s", "v", "v", "enter")
    assert "leave a small frame" in message and studio.store.boards() == []


def test_undetected_board_falls_back(studio):
    studio.desktop.region = Region(0, 0, 400, 400)
    studio.desktop.image = np.full((400, 400, 3), 120, np.uint8)
    assert "Detector found no board" in press(studio, "space")


def test_browse_and_correct(studio):
    assert "No accepted board" in press(studio, "i")
    for name in ("start_01", "opening_01"):
        picture(studio, name)
        press(studio, "t", "space", "v", "v", "enter")
    press(studio, "i")
    assert studio.mode == "browse" and "board_0001" in studio.message
    assert "board_0002" in press(studio, "right")
    press(studio, "k", "c", "v", "v")
    assert "revision 2" in press(studio, "enter")
    assert studio.store.boards()[1]["category"] == "middlegame"
    press(studio, "i", "i")
    assert studio.mode == "main"
    press(studio, "i", "q")
    assert studio.mode == "browse"


def test_window_over_region_and_missing_desktop(studio, tmp_path):
    picture(studio, "start_01")
    studio.window = lambda: (0, 0, 10, 10)
    assert "covers the region" in press(studio, "space")
    studio.desktop = None
    assert "not available" in press(studio, "space")
    assert "not available" in press(studio, "r")
    assert "Nothing to cancel" in press(studio, "escape")
    assert "again to quit" in press(studio, "q")
    press(studio, "g", "q")
    assert not studio.key("q")


def test_region_that_is_not_a_board_is_questioned(studio):
    press(studio, "r")
    x, y = VIEW[:2]
    studio.mouse(cv2.EVENT_LBUTTONDOWN, x + 50, y + 50)
    studio.mouse(cv2.EVENT_LBUTTONUP, x + 150, y + 200)
    assert "not square" in studio.message


def test_export_key(studio):
    assert "No accepted" in press(studio, "e")
    picture(studio, "start_01")
    press(studio, "t", "space", "v", "v", "enter")
    assert "not ready for training" in press(studio, "e")


def test_key_names():
    codes = (13, 27, 9, 32, 3014656, 0xFD, 0xDD, ord("v"), 2424832, 99999)
    names = ("enter", "escape", "tab", "space", "delete", "i", "I", "v", "left", "")
    assert tuple(key_name(c) for c in codes) == names


def test_desktop_uses_one_picture_per_request(desktop, tmp_path):
    _, calls, devices = desktop
    memory = tmp_path / "region.json"
    found = desk.Desktop(1, memory)
    with pytest.raises(ValueError, match="region"):
        found.take()
    with pytest.raises(ValueError, match="outside"):
        found.choose(Region(700, 0, 200, 200))
    assert calls == []
    found.choose(Region(10, 20, 300, 200))
    assert found.take().shape == (200, 300, 3) and len(calls) == 1
    assert found.whole().shape == (600, 800, 3) and len(calls) == 2
    assert all(d.closed for d in devices)
    assert found.covered((300, 100, 50, 50)) and not found.covered((310, 0, 9, 9))
    assert desk.Desktop(1, memory).region == Region(10, 20, 300, 200)
    assert desk.Desktop(2, memory).region is None


def test_window_loop(desktop, tmp_path, monkeypatch):
    """collect opens ready, handles a key and closes without a capture."""
    _, calls, _ = desktop
    codes, shown = iter([-1, ord("s"), ord("q"), ord("q")]), []
    monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, f: f(0, 5, 5, 0, None))
    monkeypatch.setattr(cv2, "imshow", lambda _, image: shown.append(image))
    monkeypatch.setattr(cv2, "waitKeyEx", lambda _: next(codes))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    assert main(["--root", str(tmp_path), "collect"]) == 0
    assert len(shown) == 3 and calls == []
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 0)
    codes = iter([-1])
    assert main(["--root", str(tmp_path), "inspect"]) == 0
    codes = iter([-1])
    assert main(["--root", str(tmp_path), "collect", "--monitor", "9"]) == 0
    assert module.TITLE and calls == []


def test_dialogs_close_their_hidden_window(tmp_path, monkeypatch):
    import subprocess
    import tkinter
    from tkinter import filedialog, simpledialog

    from chessvision.specialist.dialogs import Dialogs

    closed = []

    class Root:
        def withdraw(self):
            pass

        def attributes(self, *_):
            pass

        def destroy(self):
            closed.append(1)

    monkeypatch.setattr(tkinter, "Tk", Root)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_: "x.png")
    monkeypatch.setattr(simpledialog, "askstring", lambda *_, **k: k["initialvalue"])
    monkeypatch.setattr(simpledialog, "askinteger", lambda *_, **k: k["maxvalue"])
    dialogs = Dialogs()
    assert dialogs.file("t", [("a", "*.png")], tmp_path).name == "x.png"
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_: "")
    assert dialogs.file("t", [("a", "*.png")], None) is None
    assert dialogs.text("t", "p", "fen") == "fen"
    assert dialogs.number("t", "p", 1, 7) == 7
    assert len(closed) == 4
    sent = []

    def run(_command, input, check):
        sent.append(input)
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("sys.platform", "win32")
    assert dialogs.copy("8/8 w") and sent == [b"8/8 w"]
    monkeypatch.setattr("sys.platform", "linux")
    assert not dialogs.copy("8/8 w") and len(sent) == 1


def test_collection_works_without_pytorch(tmp_path):
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['torch'] = None;"
        "import chessvision.specialist.studio, chessvision.specialist.training_data;"
        "from chessvision.cli import main;"
        "raise SystemExit(main(['specialist', '--root', sys.argv[1], 'stats']))"
    )
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=False)
    assert done.returncode == 0
