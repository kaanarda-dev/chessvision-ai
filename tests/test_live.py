"""Phase 9 without PyTorch, a screen or a window. Project artwork only."""

import json
from dataclasses import replace
from time import perf_counter, sleep

import cv2
import numpy as np
import pytest
from live_fixture import NAMES, make_engine, squares_of

from chessvision import cli as main_cli
from chessvision.capture.monitor_manager import Region
from chessvision.capture.screen_capture import ScreenCapture
from chessvision.core.performance import Performance
from chessvision.live import app as live_app
from chessvision.live import cli, confidence, evaluation, robustness, transitions
from chessvision.live.controller import Controller
from chessvision.live.frame_manager import LatestFrame
from chessvision.live.inference_engine import from_probabilities, load_engine
from chessvision.live.models import Frame, LiveSettings, State, load_settings
from chessvision.live.performance import LivePerformance, Rate
from chessvision.live.placement import Placement
from chessvision.live.recognizer import Recognizer
from chessvision.live.replay import ReplaySource, pictures, run, score, truth
from chessvision.live.scenes import Scene
from chessvision.live.stability import changed_share
from chessvision.live.temporal_filter import TemporalFilter
from chessvision.live.view import Options, compose, square_under

BASE = Scene(fen=transitions.MIDDLE, size=480, at=(60, 40), canvas=(800, 600))


@pytest.fixture(scope="module")
def world():
    return make_engine()


def feed(recognizer, image, start=0, count=8, epoch=0, fps=30):
    """Repeat one picture and return the last state."""
    for i in range(start, start + count):
        state = recognizer.process(Frame(image, i, i / fps, epoch))
    return state


def wait(condition, seconds=20):
    end = perf_counter() + seconds
    while not condition():
        assert perf_counter() < end, "Timed out"
        sleep(0.01)


# Settings and small parts


def test_settings(tmp_path):
    path = tmp_path / "config.yaml"
    assert load_settings(path) == LiveSettings()
    path.write_text("live: {stable_ms: 200, backend: template}")
    assert load_settings(path).stable_ms == 200
    for text in (
        "live: {speed: 1}",
        "live: [1]",
        "live: {backend: x}",
        "live: {fps: 0}",
        "live: {min_confidence: 2}",
        "live: {monitor: 0}",
        "live: {",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            load_settings(path)
    from conftest import CONFIG

    assert load_settings(CONFIG) == LiveSettings()  # The repository file.


def test_top_two_margin_and_entropy():
    p = np.full((64, 13), 0.01)
    p[:, 4], p[:, 7] = 0.6, 0.29
    found = from_probabilities(p)
    assert (found.ids == 4).all() and (found.second == 7).all()
    assert np.allclose(found.margin, 0.31) and np.allclose(found.score, 0.6)
    assert np.allclose(found.entropy, -(p * np.log(p)).sum(1))
    sure = np.zeros((64, 13))
    sure[:, 0] = 1
    assert (from_probabilities(sure).entropy == 0).all()
    with pytest.raises(ValueError):
        from_probabilities(np.full((64, 13), np.nan))
    with pytest.raises(ValueError):
        from_probabilities(np.zeros((63, 13)))


def test_template_engine(world):
    painter, engine = world
    squares, labels = squares_of(painter, BASE)
    before = squares.copy()
    found = engine.classify(squares)
    assert np.array_equal(found.ids, labels) and np.array_equal(squares, before)
    assert found.kind == "separation" and found.entropy is None
    assert ((found.score >= 0) & (found.score <= 1)).all()
    assert engine.gpu_memory_mib() is None
    for wrong in (squares[:63], squares.astype(np.float32)):
        with pytest.raises(ValueError, match="64 RGB"):
            engine.classify(wrong)
    engine.close()


def test_changed_squares():
    a = np.zeros((400, 400, 3), np.uint8)
    b = a.copy()
    b[50:100, 100:150] = 200  # Row 1, column 2.
    share = changed_share(a, b, 12)
    assert np.flatnonzero(share > 0.01).tolist() == [10]
    assert share[10] == pytest.approx(1)
    assert not changed_share(a, a + 5, 12).any()  # Weak noise.
    assert changed_share(a, a[:200], 12).all()


def test_temporal_filter():
    f = TemporalFilter(LiveSettings())
    a, b = np.zeros(64, int), np.ones(64, int)
    states = [f.update(a, False, i == 0, i * 0.05) for i in range(5)]
    assert states == [State.DETECTED, *[State.ANALYZING] * 2, *[State.STABLE] * 2]
    # A highlight changes pixels but not the reading.
    assert f.update(a, False, True, 0.3) is State.STABLE
    assert f.update(b, False, True, 0.35) is State.UNSTABLE
    # Many frames in a short time are not enough.
    assert f.update(b, False, False, 0.36) is State.ANALYZING
    assert f.update(b, False, False, 0.37) is State.ANALYZING
    assert f.update(b, True, False, 0.60) is State.UNSTABLE
    # The time starts again after a doubt.
    assert f.update(b, False, False, 0.90) is State.ANALYZING
    assert f.update(b, False, True, 0.95) is State.UNSTABLE
    f = TemporalFilter(LiveSettings())
    # A long pause is not enough either: three frames must agree.
    assert f.update(a, False, True, 0) is State.DETECTED
    assert f.update(a, False, False, 9) is State.ANALYZING
    assert f.update(a, False, False, 10) is State.STABLE


def test_latest_frame_is_bounded():
    slot, frames = LatestFrame(), [Frame(None, i, float(i)) for i in range(5)]
    for frame in frames:
        slot.put(frame)
    assert slot.take(0) is frames[-1] and slot.replaced == 4
    assert slot.take(0) is None
    slot.put(frames[0])
    slot.clear()
    assert slot.take(0) is None
    slot.close()
    slot.put(frames[0])
    assert slot.take() is None  # Returns at once although no timeout is given.


def test_rates():
    rate = Rate(2)
    assert rate.value(0) == 0
    for i in range(21):
        rate.tick(i / 10)
    assert rate.value(2.0) == pytest.approx(10)
    assert rate.value(9) == 0 and rate.count == 21
    stats = LivePerformance()
    stats.tick("capture", 1.0)
    stats.add("inference", 5)
    stats.add("inference", 7)
    found = stats.snapshot(1.5)
    assert found["median_ms"] == dict(inference=6) and found["fps"]["capture"] == 0
    stats.reset()
    assert stats.snapshot()["median_ms"] == {}


# Doubts and remarks


def test_warnings_never_forbid_a_position():
    ids = truth("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "white")
    assert confidence.warnings(ids) == []
    assert confidence.warnings(np.zeros(64, int)) == ["No white king", "No black king"]
    odd = ids.copy()
    odd[[32, 33, 0]] = 6, 6, 1
    text = confidence.warnings(odd, ids)
    assert "3 white kings" in text and "Pawn on a terminal rank" in text
    assert "34 pieces, more than 32" in text
    assert confidence.suspicious_kings(odd) == [32, 33, 60]
    assert "32 squares changed at once" in confidence.warnings(np.zeros(64, int), ids)
    odd = ids.copy()
    odd[52] = 0
    assert confidence.warnings(odd, ids) == ["Only one square changed"]


def test_a_held_piece_raises_doubt(world):
    painter, engine = world
    settings = LiveSettings()
    still, _ = squares_of(painter, BASE)
    assert not any(robustness_reasons(engine, still, settings))
    for dx in (0.15, 0.3, 0.5):
        held = replace(BASE, hidden=("f3",), floating=(("white_knight", 4 + dx, 3.0),))
        squares, _ = squares_of(painter, held)
        reasons = robustness_reasons(engine, squares, settings)
        assert reasons[28] or reasons[29]
        relaxed = replace(settings, edge_share=1.0, min_overlap=0, min_separation=0)
        assert not any(robustness_reasons(engine, squares, relaxed))


def robustness_reasons(engine, squares, settings):
    found = engine.classify(squares)
    return confidence.uncertain(found, squares, settings, engine.placement)


def test_placement_ignores_a_common_shift_and_unknown_classes(world):
    painter, engine = world
    squares, labels = squares_of(painter, BASE)
    moved = np.roll(squares, 1, axis=2)
    assert (engine.placement.overlap(moved, labels, 0.78) >= 0.78).all()
    assert (engine.placement.overlap(squares, np.zeros(64, int), 0.78) == 1).all()
    pawns = labels == 1
    only = Placement(squares[pawns], labels[pawns])
    assert (only.overlap(squares, labels, 0.78)[labels == 6] == 1).all()


# Recognizer


def test_stationary_board_is_read_once(world):
    painter, engine = world
    image = painter.draw(BASE)
    before, recognizer = image.copy(), Recognizer(engine)
    states = [recognizer.process(Frame(image, i, i / 30)) for i in range(10)]
    assert [s.inferred for s in states] == [True] + [False] * 9
    assert states[0].state is State.DETECTED and states[0].confirmed is None
    last = states[-1]
    assert last.state is State.STABLE and last.stable_updates == 1
    assert np.array_equal(last.confirmed, truth(BASE.fen, "white"))
    assert np.array_equal(image, before)  # No overlay on the captured frame.
    e4 = last.square("e4")
    assert (e4.piece, e4.color, e4.class_id, e4.stable) == ("pawn", "white", 1, True)
    assert e4.box == (60 + 4 * 60, 40 + 4 * 60, 60, 60) and e4.frame_id == 9
    assert e4.uncertain == () and not e4.changed and last.square("z9") is None
    assert last.pieces == 32 and last.uncertain == ()


def test_changed_squares_and_history(world):
    painter, engine = world
    recognizer = Recognizer(engine)
    feed(recognizer, painter.draw(BASE))
    after = transitions.moved(BASE, "f1c4")
    state = feed(recognizer, painter.draw(after), 8, 2)
    assert state.confirmed is None and state.last_stable is not None
    assert set(state.changed) == {"f1", "c4"}
    state = feed(recognizer, painter.draw(after), 10)
    assert set(state.changed) == {"f1", "c4"} and state.stable_updates == 2
    assert np.array_equal(state.previous_stable, truth(BASE.fen, "white"))
    assert np.array_equal(state.confirmed, truth(after.fen, "white"))


def test_orientation_names_squares(world):
    painter, engine = world
    image = painter.draw(replace(BASE, orientation="black"))
    recognizer = Recognizer(engine, orientation="black")
    state = feed(recognizer, image)
    assert state.squares[0].square == "h1" and state.square("e4").piece == "pawn"
    recognizer.set_orientation("white")
    state = recognizer.process(Frame(image, 20, 1.0))
    assert state.confirmed is None and state.last_stable is None
    assert state.squares[0].square == "a8"


def test_old_frames_are_rejected(world):
    painter, engine = world
    image = painter.draw(BASE)
    recognizer = Recognizer(engine)
    assert recognizer.process(Frame(image, 5, 1.0, 1)) is not None
    assert recognizer.process(Frame(image, 5, 1.1, 1)) is None
    assert recognizer.process(Frame(image, 6, 0.9, 1)) is None
    assert recognizer.process(Frame(image, 9, 2.0, 0)) is None
    # A new epoch starts without any memory.
    feed(recognizer, image, 40, epoch=1)
    state = recognizer.process(Frame(image, 60, 3.0, 2))
    assert state.state is State.DETECTED and state.last_stable is None
    with pytest.raises(ValueError, match="No recognition backend"):
        Recognizer(None).process(Frame(image, 0, 0.0))


def test_lost_board_is_never_confirmed(world):
    painter, engine = world
    empty = painter.draw(replace(BASE, board=False))
    recognizer = Recognizer(engine)
    assert feed(recognizer, empty, 0, 2).state is State.SEARCHING
    feed(recognizer, painter.draw(BASE), 10)
    state = feed(recognizer, empty, 18, 1)
    assert state.state is State.LOST and state.raw is None and state.box is None
    assert state.confirmed is None and state.last_stable is not None
    state = feed(recognizer, empty, 19, 60)
    assert state.state is State.SEARCHING and state.last_stable is None
    state = feed(recognizer, painter.draw(BASE), 80, 10)
    assert state.state is State.STABLE


def test_board_only_region(world):
    painter, engine = world
    x, y, w, h = BASE.box
    board = painter.draw(BASE)[y : y + h, x : x + w]
    recognizer = Recognizer(engine, detect=False)
    state = feed(recognizer, board)
    assert state.state is State.STABLE and state.box == (0, 0, 480, 480)
    assert state.detection_confidence is None
    state = feed(recognizer, board[:300], 8, 1)
    assert state.raw is None and "square" in state.message


@pytest.fixture(scope="module")
def scored(world):
    """All drawn sequences on smaller screens."""
    painter, engine = world
    out = {}
    for name, steps in transitions.sequences().items():
        out[name] = score(Recognizer(engine), painter, steps)
    return out


def test_sequences_have_no_false_confirmation(scored):
    assert len(scored) == 10
    for name, found in scored.items():
        assert found["false_stable_frames"] == 0, name
        assert found["confirmed_while_piece_in_air"] == 0, name
        assert found["missed"] == 0 and found["consistent"], name
        assert found["max_delay_ms"] <= 500, name
    assert scored["stationary"]["inferences"] == 1
    assert scored["disappearance"]["last_state"] == "SEARCHING"


# Replay files and command line


def test_replay_folder_and_video(world, tmp_path):
    painter, engine = world
    folder = tmp_path / "frames"
    folder.mkdir()
    image = painter.draw(BASE)
    for i in range(8):
        cv2.imwrite(str(folder / f"{i:03}.png"), image)
    found = run(Recognizer(engine), pictures(folder))
    assert found["frames"] == 8 and found["inferences"] == 1
    assert found["confirmed_positions"][0]["ids"] == truth(BASE.fen, "white").tolist()
    assert len(list(pictures(folder / "000.png"))) == 1
    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, image.shape[1::-1]
    )
    for _ in range(3):
        writer.write(image)
    writer.release()
    assert len(list(pictures(video))) == 3
    (tmp_path / "empty").mkdir()
    (tmp_path / "bad.avi").write_bytes(b"no video")
    for path in ("empty", "bad.avi", "missing.png"):
        with pytest.raises(ValueError):
            list(pictures(tmp_path / path))
    with pytest.raises(ValueError, match="no frames"):
        run(Recognizer(engine), [])


def test_command_line_replay(world, tmp_path, monkeypatch, capsys):
    painter, engine = world
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    image = tmp_path / "one.png"
    cv2.imwrite(str(image), painter.draw(BASE))
    asked = []

    def load(backend, device, **_):
        asked.append((backend, device))
        return engine

    monkeypatch.setattr("chessvision.live.inference_engine.load_engine", load)
    config = tmp_path / "none.yaml"
    common = ["live", "--config", str(config)]
    line = [*common, "--replay", str(image), "--backend", "template", "--device", "cpu"]
    assert main_cli.main(line) == 0
    assert json.loads(capsys.readouterr().out)["frames"] == 1
    assert asked == [("template", "cpu")]
    assert main_cli.main([*common, "--window"]) == 1
    assert main_cli.main([*common, "--replay", str(tmp_path / "x")]) == 1
    assert "Not found" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["--orientation", "left"])


def test_load_engine_refuses_unknown_experiments(tmp_path):
    with pytest.raises((ValueError, OSError)):
        load_engine("template", root=tmp_path)


def test_evaluations(world, tmp_path, monkeypatch, capsys):
    painter, engine = world
    # The real folder depends on whether the project is inside OneDrive.
    monkeypatch.setattr(
        "chessvision.dataset.manifest.default_root", lambda: tmp_path / "datasets"
    )
    monkeypatch.setattr(evaluation, "Store", lambda: None)
    monkeypatch.setattr(evaluation.Painter, "from_theme", lambda store: painter)
    monkeypatch.setattr(evaluation, "ROUNDS", 5)
    monkeypatch.setattr(evaluation, "capacity", lambda *a, seconds=0.1: 1.0)
    monkeypatch.setattr(evaluation, "window", lambda *a: {})
    few = robustness.cases()[::90]
    monkeypatch.setattr(robustness, "cases", lambda: few)
    monkeypatch.setattr(robustness, "FENS", robustness.FENS[:1])
    monkeypatch.setattr(robustness, "OFFSETS", (0, 1))
    short = {"stationary": transitions.rest(BASE, 8)}
    monkeypatch.setattr(evaluation, "sequences", lambda: short)
    monkeypatch.setattr(
        "chessvision.live.inference_engine.load_engine", lambda *a, **k: engine
    )
    for kind in cli.KINDS:
        arguments = ["--evaluate", kind, "--config", str(tmp_path / "none.yaml")]
        assert cli.main(arguments) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["kind"] == kind and "no physical capture" in report["source"]
        if kind == "robustness":
            groups = report["result"]["groups"]
            assert groups["size"]["template"]["wrong"] == 0
            assert report["result"]["box_offset"]["640"]["0"]["template"]["wrong"] == 0
        elif kind == "benchmark":
            times = report["result"]["template"]["milliseconds"]
            assert "inference" not in times["unchanged"]
    folder = tmp_path / "specialist" / "live_reports"
    assert len(list(folder.glob("*.json"))) == 3


# Controller


def controller(world, images=None, **options):
    painter, engine = world
    images = images or [painter.draw(BASE)]
    return Controller(
        options.pop("load", lambda *_: engine),
        lambda: ReplaySource(lambda: images, 60, loop=options.get("loop", True)),
        LiveSettings(backend="template", device="cpu"),
    )


def test_controller_reads_pauses_and_closes(world):
    control = controller(world)
    try:
        wait(lambda: control.view().engine is not None)
        view = control.view()
        assert not view.running and view.frame is None
        assert (
            view.state.state is State.PAUSED
            and control.stats.rates["capture"].count == 0
        )
        control.start()
        wait(lambda: control.view().state.state is State.STABLE)
        assert control.view().state.confirmed is not None
        control.set_orientation("black")
        assert control.view().state.confirmed is None  # Invalid immediately.
        wait(lambda: control.view().state.state is State.STABLE)
        assert control.view().state.squares[0].square == "h1"
        control.set_detect(False)
        wait(lambda: "square" in control.view().state.message)
        control.set_detect(True)
        control.reset()
        wait(lambda: control.view().state.state is State.STABLE)
        control.pause()
        sleep(0.1)
        view = control.view()
        assert view.state.state is State.PAUSED and view.state.confirmed is None
        assert view.state.raw is None and view.state.last_stable is None
    finally:
        control.close()
    assert not any(t.is_alive() for t in control._threads)


def test_backend_switch_reuses_engines(world):
    painter, engine = world
    loads = []

    def load(backend, device):
        loads.append((backend, device))
        if backend == "specialist" and device == "cpu":
            raise ValueError("broken file")
        return engine

    control = controller(world, load=load)
    try:
        wait(lambda: control.view().engine is not None)
        assert control.switch() == ("specialist", "auto")
        wait(lambda: control._active == ("specialist", "auto"))
        assert "No CUDA" in control.view().notice
        assert control.switch() == ("specialist", "cpu")
        wait(lambda: control.view().error is not None)
        assert "broken file" in control.view().error
        assert control.wanted == ("specialist", "auto")  # Keeps the working one.
        control._wanted = ("template", "cpu")
        wait(lambda: control._active == ("template", "cpu"))
        assert loads.count(("template", "cpu")) == 1
    finally:
        control.close()


def test_failing_gpu_falls_back_to_the_cpu(world):
    painter, engine = world

    class Broken:
        name, backend, device, info, placement = "x", "specialist", "cuda:0", {}, None

        def classify(self, squares):
            raise RuntimeError("CUDA out of memory")

        def close(self):
            pass

    control = Controller(
        lambda backend, device: Broken() if device == "auto" else engine,
        lambda: ReplaySource(lambda: [painter.draw(BASE)], 60, loop=True),
    )
    try:
        control.start()
        wait(lambda: control.view().state.state is State.STABLE)
        assert control.wanted == ("specialist", "cpu")
        assert "GPU failed" in control.view().notice
    finally:
        control.close()


def test_nothing_is_captured_before_start(world, desktop):
    layout, calls, devices = desktop
    painter, engine = world
    control = Controller(lambda *_: engine, monitor=1)
    app = live_app.LiveApp(control)
    try:
        wait(lambda: control.view().engine is not None)
        for _ in range(3):
            app.render()
        for key in "ogclhbtxkzvp":
            assert app.key(ord(key))
        assert calls == []
        control.set_region(Region(10, 10, 200, 200))
        sleep(0.1)
        assert calls == []
        control.start()
        wait(lambda: calls)
        assert calls[0] == dict(left=10, top=10, width=200, height=200)
        control.pause()
        sleep(0.15)
        count = len(calls)
        sleep(0.15)
        assert len(calls) == count
        layout[1]["width"] = 100  # The display changed meanwhile.
        control.start()
        wait(lambda: control.view().error is not None)
        assert not control.running and "Capture stopped" in control.view().error
    finally:
        control.close()
    assert all(d.closed for d in devices)


# Window


def finished(control, options=None):
    canvas, placed = compose(
        control.view(), options or Options(), control.stats.snapshot(), Performance()
    )
    return canvas, placed


def test_overlays_never_touch_the_frame(world):
    control = controller(world)
    everything = Options(
        grid=True, coordinates=True, labels=True, scores=True, selected="e4"
    )
    try:
        empty, _ = finished(control)
        control.start()
        wait(lambda: control.view().state.state is State.STABLE)
        view = control.view()
        before = view.frame.image.copy()
        full, placed = finished(control, everything)
        plain, _ = finished(control, Options(clean=True, hud=False, board=False))
        assert np.array_equal(view.frame.image, before)
        assert full.shape == empty.shape and not np.array_equal(full, plain)
        assert square_under(view, placed, 672 + 4 * 55 + 5, 92 + 4 * 55 + 5) == "e4"
        x, y = placed.to_canvas(60 + 4.5 * 60, 40 + 4.5 * 60)
        assert square_under(view, placed, x, y) == "e4"
        assert square_under(view, placed, 1, 1) is None
        control.pause()
        _, placed = finished(control)
        assert square_under(control.view(), placed, x, y) is None
    finally:
        control.close()


def test_doubtful_and_lost_boards_are_drawn(world):
    painter, engine = world
    held = replace(
        BASE, hidden=("f3",), floating=(("white_king", 4.5, 3.0),), marked=("f3",)
    )
    gone = painter.draw(replace(BASE, board=False))
    images = [painter.draw(BASE)] * 15 + [painter.draw(held)] * 20 + [gone] * 5000
    control = controller(world, images)
    seen = set()
    try:
        control.start()

        def look():
            state = control.view().state
            if state.state not in seen:
                seen.add(state.state)
                finished(control)
            return State.LOST in seen

        wait(look)
        assert {State.STABLE, State.UNSTABLE, State.LOST} <= seen
    finally:
        control.close()


shown_at = []


@pytest.fixture
def gui(monkeypatch):
    shown, keys, placed = [], [], []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a: None)
    monkeypatch.setattr(cv2, "setWindowTitle", lambda *a: None)
    monkeypatch.setattr(cv2, "moveWindow", lambda *a: placed.append(a[1:]))
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.append(image))
    monkeypatch.setattr(cv2, "waitKey", lambda d: ord(keys.pop(0)) if keys else -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    shown_at.clear()
    shown_at.append(placed)
    return shown, keys


def test_window_keys(world, gui, tmp_path):
    shown, keys = gui
    control = controller(world)
    app = live_app.LiveApp(control, tmp_path / "saved", replay=True)
    keys += ["s", "g", "r", "n", "f", "m", "q", "q", "x"]
    app.run()
    assert keys == ["x"] and app.options.grid and control.wanted[0] == "specialist"
    assert not (tmp_path / "saved").exists()  # There was no frame to save.
    assert len(shown) == 8


def test_snapshot_only_on_request(world, tmp_path):
    control = controller(world)
    app = live_app.LiveApp(control, tmp_path / "saved", replay=True)
    try:
        app.key(ord(" "))
        wait(lambda: control.view().state.state is State.STABLE)
        app.render()
        assert not (tmp_path / "saved").exists()
        app.key(ord("s"))
        (folder,) = (tmp_path / "saved").iterdir()
        names = {p.name for p in folder.iterdir()}
        assert names == {
            "window.png",
            "board.png",
            "squares",
            "frame.png",
            "state.json",
        }
        saved = json.loads((folder / "state.json").read_text())
        assert saved["state"] == "STABLE" and len(saved["squares"]) == 64
        app._mouse(cv2.EVENT_LBUTTONDOWN, 672 + 4 * 55 + 5, 92 + 4 * 55 + 5, 0, None)
        assert app.options.selected == "e4"
        app._mouse(cv2.EVENT_LBUTTONDOWN, 672 + 4 * 55 + 5, 92 + 4 * 55 + 5, 0, None)
        assert app.options.selected is None
    finally:
        control.close()


def test_region_selection(world, desktop, gui, monkeypatch):
    layout, calls, devices = desktop
    control = Controller(lambda *_: world[1], monitor=1)
    app = live_app.LiveApp(control)
    try:
        app.key(ord("r"))
        assert len(calls) == 1 and app.selection is not None  # One picture.
        app.key(ord("r"))
        assert app.selection is None
        app.key(ord("r"))
        app._mouse(cv2.EVENT_LBUTTONDOWN, 0, 0, 0, None)
        app._mouse(cv2.EVENT_LBUTTONUP, 739, 554, 0, None)
        assert app.step() and app.selection is None
        assert control.region == Region(0, 0, 400, 300) and not control.running
        assert len(calls) == 2
        app.key(ord("n"))
        assert control.monitor == 2 and control.region is None
        app.key(ord("f"))
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 0)
        assert not app.step()  # Closed with the mouse.
    finally:
        control.close()
    assert all(d.closed for d in devices)


def test_capture_and_replay_share_one_interface():
    names = ("resume", "pause", "grab", "delay", "close")
    assert all(hasattr(ReplaySource, n) and hasattr(ScreenCapture, n) for n in names)
    source = ReplaySource(lambda: [np.zeros((2, 2, 3), np.uint8)], 30)
    source.resume()
    assert source.grab() is not None and source.grab() is None and source.finished


def test_live_main_opens_ready(world, desktop, gui, tmp_path, monkeypatch):
    layout, calls, devices = desktop
    shown, keys = gui
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(
        "chessvision.live.inference_engine.load_engine", lambda *a, **k: world[1]
    )
    config = ["--config", str(tmp_path / "none.yaml")]
    keys += ["o", "q", "q"]
    assert cli.main([*config, "--debug", "--orientation", "black"]) == 0
    assert calls == [] and len(shown) == 3
    assert shown_at[0] == [(-1560, -80)]  # The other display.
    assert cli.main([*config, "--monitor", "7"]) == 1
    assert len(NAMES) == 13
