"""Smoke tests: video in -> frames out."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from vision.extract_frames import main as extract_cli
from vision.io.video import VideoReader, extract_frames, is_stream


def test_reader_reports_metadata(synthetic_video: Path) -> None:
    with VideoReader(synthetic_video) as vr:
        info = vr.info
    assert (info.width, info.height) == (320, 240)
    assert info.fps == pytest.approx(10.0, abs=0.1)
    assert info.frame_count == 30


def test_frames_have_correct_shape_and_timestamps(synthetic_video: Path) -> None:
    with VideoReader(synthetic_video) as vr:
        frames = list(vr.frames())
    assert len(frames) == 30
    assert frames[0].image.shape == (240, 320, 3)
    assert frames[10].timestamp_s == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("stride", "max_frames", "expected"), [(1, None, 30), (5, None, 6), (2, 4, 4)]
)
def test_stride_and_max_frames(
    synthetic_video: Path, stride: int, max_frames: int | None, expected: int
) -> None:
    with VideoReader(synthetic_video) as vr:
        frames = list(vr.frames(stride=stride, max_frames=max_frames))
    assert len(frames) == expected
    assert all(f.index % stride == 0 for f in frames)


def test_extract_frames_writes_readable_images(synthetic_video: Path, tmp_path: Path) -> None:
    paths = extract_frames(synthetic_video, tmp_path / "frames", stride=10)
    assert [p.name for p in paths] == ["frame_000000.jpg", "frame_000010.jpg", "frame_000020.jpg"]
    img = cv2.imread(str(paths[0]))
    assert img is not None and img.shape == (240, 320, 3)


def test_cli_end_to_end(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli_frames"
    assert extract_cli([str(synthetic_video), "--out", str(out), "--stride", "3"]) == 0
    assert len(list(out.glob("*.jpg"))) == 10


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        VideoReader("does/not/exist.mp4")


def test_invalid_stride_raises(synthetic_video: Path) -> None:
    with VideoReader(synthetic_video) as vr, pytest.raises(ValueError):
        next(vr.frames(stride=0))


def test_stream_detection() -> None:
    assert is_stream("rtsp://cam1.local:554/stream")
    assert not is_stream("data/raw/videos/a.mp4")


def test_start_offset(synthetic_video: Path) -> None:
    with VideoReader(synthetic_video) as vr:
        frames = list(vr.frames(start=10, stride=5))
    assert [f.index for f in frames] == [10, 15, 20, 25]
    assert frames[0].timestamp_s == pytest.approx(1.0)
