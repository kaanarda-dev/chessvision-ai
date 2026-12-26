"""A mailbox for one frame. A newer frame replaces an unread older one."""

from threading import Condition

from .models import Frame


class LatestFrame:
    """Bounded by design: slow recognition skips frames instead of queueing."""

    def __init__(self):
        self._ready = Condition()
        self._frame: Frame | None = None
        self._closed = False
        self.replaced = 0

    def put(self, frame: Frame) -> None:
        with self._ready:
            if self._closed:
                return
            self.replaced += self._frame is not None
            self._frame = frame
            self._ready.notify()

    def take(self, timeout: float | None = None) -> Frame | None:
        """Wait for a frame. None after the timeout, or once closed."""
        with self._ready:
            self._ready.wait_for(
                lambda: self._closed or self._frame is not None, timeout
            )
            frame, self._frame = self._frame, None
            return frame

    def clear(self) -> None:
        with self._ready:
            self._frame = None

    def close(self) -> None:
        with self._ready:
            self._closed, self._frame = True, None
            self._ready.notify_all()
