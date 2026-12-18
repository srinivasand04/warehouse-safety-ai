"""Synthetic test video: a 'forklift' box and a 'person' box on converging paths.

Used for offline smoke tests and CI, where downloading real footage is not possible.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def make_synthetic_video(
    out_path: str | Path,
    *,
    num_frames: int = 90,
    fps: float = 30.0,
    width: int = 640,
    height: int = 360,
) -> Path:
    """Write an MP4 where two boxes move toward each other. Returns the written path."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open a VideoWriter for {out}")

    try:
        for i in range(num_frames):
            t = i / max(num_frames - 1, 1)
            frame = np.full((height, width, 3), 60, dtype=np.uint8)  # grey 'floor'
            # Forklift (orange) drives left -> right along the middle aisle.
            fx = int(20 + t * (width - 140))
            cv2.rectangle(
                frame, (fx, height // 2 - 30), (fx + 100, height // 2 + 30), (0, 140, 255), -1
            )
            # Person (green) walks top -> bottom across the aisle.
            px = width // 2 - 10
            py = int(10 + t * (height - 70))
            cv2.rectangle(frame, (px, py), (px + 20, py + 50), (0, 200, 0), -1)
            cv2.putText(
                frame,
                f"frame {i}",
                (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    logger.info("Wrote synthetic video %s (%d frames @ %.1f fps)", out, num_frames, fps)
    return out
