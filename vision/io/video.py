"""Read frames from a video file or RTSP stream, and dump them to disk.

This is the entry point of the whole pipeline: everything downstream (detect, track,
forecast) consumes the `Frame` objects yielded here.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


@dataclass(frozen=True, slots=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int  # -1 for live streams / unknown


@dataclass(frozen=True, slots=True)
class Frame:
    index: int  # index in the source video (not after stride)
    timestamp_s: float  # index / fps; used later for speed (m/s) and TTC
    image: np.ndarray  # BGR, HxWx3, uint8


def safe_name(source: str | Path) -> str:
    """For logs: a camera address can hold a user name, password or key; only the host is shown."""
    if not is_stream(source):
        return str(source)
    url = urlsplit(str(source))
    return f"{url.scheme}://{url.hostname or '?'}/..."


def is_stream(source: str | Path) -> bool:
    return str(source).lower().startswith(_STREAM_PREFIXES)


class VideoReader:
    """Context-managed wrapper around cv2.VideoCapture.

    >>> with VideoReader("clip.mp4") as vr:
    ...     for frame in vr.frames(stride=5):
    ...         ...
    """

    def __init__(self, source: str | Path) -> None:
        self.source = str(source)
        if not is_stream(source) and not Path(source).is_file():
            raise FileNotFoundError(f"Video not found: {source}")
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> VideoReader:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def open(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video source: {safe_name(self.source)}")
        self._cap = cap
        info = self.info
        logger.info(
            "Opened %s: %dx%d @ %.2f fps, frames=%d",
            safe_name(self.source),
            info.width,
            info.height,
            info.fps,
            info.frame_count,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def cap(self) -> cv2.VideoCapture:
        if self._cap is None:
            raise RuntimeError("VideoReader is not open; use it as a context manager")
        return self._cap

    @property
    def info(self) -> VideoInfo:
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoInfo(
            fps=fps if fps > 0 else 30.0,  # some streams report 0; assume 30
            width=int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=count if count > 0 else -1,
        )

    def frames(
        self, *, stride: int = 1, max_frames: int | None = None, start: int = 0
    ) -> Iterator[Frame]:
        """Yield every `stride`-th frame from frame `start`, up to `max_frames` yielded frames."""
        if stride < 1:
            raise ValueError("stride must be >= 1")
        if start < 0:
            raise ValueError("start must be >= 0")
        fps = self.info.fps
        if start:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx, yielded = start, 0
        while max_frames is None or yielded < max_frames:
            if (idx - start) % stride == 0:
                ok, img = self.cap.read()
                if not ok:
                    break
                yield Frame(index=idx, timestamp_s=idx / fps, image=img)
                yielded += 1
            else:
                # grab() advances without decoding: much cheaper for skipped frames.
                if not self.cap.grab():
                    break
            idx += 1


def extract_frames(
    source: str | Path,
    out_dir: str | Path,
    *,
    stride: int = 1,
    max_frames: int | None = None,
    image_ext: str = ".jpg",
    jpeg_quality: int = 95,
) -> list[Path]:
    """Write frames from `source` into `out_dir` as frame_000000.jpg, ... Returns paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = (
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if image_ext.lower() in (".jpg", ".jpeg") else []
    )

    written: list[Path] = []
    with VideoReader(source) as reader:
        for frame in reader.frames(stride=stride, max_frames=max_frames):
            path = out / f"frame_{frame.index:06d}{image_ext}"
            if not cv2.imwrite(str(path), frame.image, params):
                raise RuntimeError(f"Failed to write {path}")
            written.append(path)

    logger.info("Extracted %d frames to %s", len(written), out)
    return written
