"""A camera that never waits: always hands out the newest picture and drops the ones missed.

Detection is slower than the camera. Reading every frame would fall further behind each second,
and a warning about the past is useless.
"""

from __future__ import annotations

import logging
import threading
import time

from vision.io.video import Frame, VideoReader, is_stream

logger = logging.getLogger(__name__)


class CameraLost(Exception):
    """No new picture: the camera is gone, the network is down, or the file ended."""


class LiveCamera:
    """Reads in the background. Times are seconds since the first picture, by the wall clock."""

    def __init__(self, source: str, max_fps: float | None = None) -> None:
        self.source = source
        self._paced = not is_stream(source)  # a file plays at its own speed, like a camera
        self._min_gap_s = 1 / max_fps if max_fps else 0.0
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._ended: str | None = None
        self._stop = threading.Event()
        self._last_given = -1
        self._last_t = -1e9
        self._thread = threading.Thread(target=self._read, name="camera", daemon=True)

    def __enter__(self) -> LiveCamera:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)  # a stuck network read ends later by itself

    def _read(self) -> None:
        reason = "the video ended"
        try:
            with VideoReader(self.source) as reader:
                t0: float | None = None
                for f in reader.frames():
                    if self._stop.is_set():
                        return
                    now = time.monotonic()
                    t0 = now if t0 is None else t0
                    if self._paced and (wait := t0 + f.timestamp_s - now) > 0:
                        time.sleep(wait)
                    frame = Frame(f.index, time.monotonic() - t0, f.image)
                    with self._cond:
                        self._latest = frame
                        self._cond.notify_all()
        except Exception as exc:
            reason = str(exc)
        finally:
            with self._cond:
                self._ended = reason
                self._cond.notify_all()

    def next(self, timeout_s: float = 5.0) -> Frame:
        """The newest picture not handed out yet. Raises CameraLost when none comes."""
        deadline = time.monotonic() + timeout_s
        while True:
            with self._cond:
                f = self._latest
                if f is not None and f.index > self._last_given:
                    early = self._last_t + self._min_gap_s - f.timestamp_s
                    if early <= 0 or self._ended:
                        self._last_given, self._last_t = f.index, f.timestamp_s
                        return f
                elif self._ended is not None:
                    raise CameraLost(self._ended)
                left = deadline - time.monotonic()
                if left <= 0:
                    raise CameraLost(f"no picture for {timeout_s:g} s")
                self._cond.wait(left)
