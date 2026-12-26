"""Offline replay of pictures, videos and drawn sequences. No screen capture."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from chessvision.dataset.classes import CLASSES
from chessvision.evaluation.real.importer import read_image

from .models import Frame, State
from .recognizer import Recognizer
from .scenes import Painter, Scene

IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
RECOVERY = 500  # A settled part at least this long (ms) should be confirmed.


def pictures(path: Path) -> Iterator[np.ndarray]:
    """BGR frames of an image, a folder in name order, or a local video."""
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGES)
        if not files:
            raise ValueError(f"No images in {path}")
        for file in files:
            yield read_image(file)
    elif path.suffix.lower() in IMAGES and path.is_file():
        yield read_image(path)
    elif path.suffix.lower() in VIDEOS and path.is_file():
        video = cv2.VideoCapture(str(path))
        try:
            count = 0
            while True:
                good, image = video.read()
                if not good:
                    break
                count += 1
                yield image
            if not count:
                raise ValueError(f"Cannot read frames from {path}")
        finally:
            video.release()
    else:
        raise ValueError(f"Expected an image, a folder or a video: {path}")


class ReplaySource:
    """Same interface as ScreenCapture, so the window can play a recording."""

    def __init__(self, open_frames: Callable[[], Iterable], fps: int = 30, loop=False):
        self._open, self.period, self.loop = open_frames, 1 / fps, loop
        self._frames: Iterator | None = None
        self.paused, self.finished, self._next = True, False, 0.0

    def resume(self) -> None:
        self.paused, self._next = False, perf_counter()

    def pause(self) -> None:
        self.paused = True

    @property
    def delay(self) -> float:
        return max(0.0, self._next - perf_counter())

    def grab(self) -> np.ndarray | None:
        """The next picture, or None when the recording has ended."""
        if self._frames is None:
            self._frames = iter(self._open())
        image = next(self._frames, None)
        if image is None and self.loop:
            self._frames = iter(self._open())
            image = next(self._frames, None)
        self.finished = image is None
        self._next = max(self._next + self.period, perf_counter() - self.period)
        return image

    def close(self) -> None:
        self.pause()
        self._frames = None


def run(recognizer: Recognizer, images: Iterable, fps: float = 30) -> dict:
    """Summary of a recording without known truth. Frame times are i / fps."""
    states, spent, distinct = {}, [], []
    inferences = detections = frames = 0
    for i, image in enumerate(images):
        start = perf_counter()
        state = recognizer.process(Frame(image, i, i / fps))
        spent.append(1000 * (perf_counter() - start))
        frames += 1
        states[state.state.value] = states.get(state.state.value, 0) + 1
        inferences += state.inferred
        detections += state.detected_now
        if state.confirmed is not None and (
            not distinct or distinct[-1]["ids"] != state.confirmed.tolist()
        ):
            distinct.append(
                dict(
                    frame=i,
                    seconds=round(i / fps, 3),
                    ids=state.confirmed.tolist(),
                    warnings=list(state.warnings),
                )
            )
    if not frames:
        raise ValueError("The recording has no frames")
    return dict(
        frames=frames,
        states=states,
        inferences=inferences,
        detections=detections,
        median_ms=round(float(np.median(spent)), 2),
        confirmed_positions=distinct,
    )


def truth(fen: str, orientation: str) -> np.ndarray:
    names = [c.name for c in CLASSES]
    labels = Scene(fen=fen, orientation=orientation).labels
    return np.array([names.index(name) for name in labels])


def score(recognizer: Recognizer, painter: Painter, steps: list, fps: int = 30) -> dict:
    """Delay, false and missed confirmations of one drawn sequence."""
    drawn: dict[int, np.ndarray] = {}
    segments, last = [], None
    false = held = inferences = detections = skipped_unchanged = 0
    seen, expected = [], []
    states: dict[str, int] = {}
    for i, step in enumerate(steps):
        now = i / fps
        if id(step.scene) not in drawn:
            drawn = {id(step.scene): painter.draw(step.scene)}
        if step.epoch != recognizer.epoch:
            recognizer.set_orientation(step.scene.orientation)
        state = recognizer.process(Frame(drawn[id(step.scene)], i, now, step.epoch))
        states[state.state.value] = states.get(state.state.value, 0) + 1
        inferences += state.inferred
        detections += state.detected_now
        same_picture = last is not None and last.scene == step.scene
        skipped_unchanged += same_picture and not state.inferred
        if step.settled and not (same_picture and last.settled):
            segments.append(dict(start=now, delay=None, frames=0))
            if not expected or expected[-1] != step.settled:
                expected.append(step.settled)
        if step.settled:
            segments[-1]["frames"] += 1
        if state.confirmed is not None:
            side = step.scene.orientation
            fits = [
                f
                for f in step.allowed
                if np.array_equal(truth(f, side), state.confirmed)
            ]
            false += not fits
            held += bool(step.scene.floating)
            if fits and (not seen or seen[-1] != fits[0]):
                seen.append(fits[0])
            if fits and step.settled in fits and segments[-1]["delay"] is None:
                segments[-1]["delay"] = 1000 * (now - segments[-1]["start"])
        last = step
    delays = [s["delay"] for s in segments if s["delay"] is not None]
    long = [s for s in segments if 1000 * s["frames"] / fps >= RECOVERY]
    return dict(
        frames=len(steps),
        settled_parts=len(segments),
        missed=sum(s["delay"] is None for s in long),
        first_delay_ms=None if not segments else segments[0]["delay"],
        median_delay_ms=round(float(np.median(delays)), 1) if delays else None,
        max_delay_ms=round(max(delays), 1) if delays else None,
        false_stable_frames=int(false),
        confirmed_while_piece_in_air=int(held),
        consistent=seen == expected,
        inferences=int(inferences),
        detections=int(detections),
        unchanged_frames_without_inference=int(skipped_unchanged),
        last_state=state.state.value,
        states=states,
        old_position_kept_at_end=state.last_stable is not None
        and state.state is not State.STABLE,
    )
