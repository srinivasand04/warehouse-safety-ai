"""CLI: video in -> frames out.

python -m vision.extract_frames data/raw/videos/synthetic_crossing.mp4 --stride 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.config import get_settings
from core.logging import setup_logging
from vision.io.video import extract_frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract frames from a video file or RTSP URL.")
    parser.add_argument("source", help="Video path or rtsp:// URL")
    parser.add_argument(
        "--out", type=Path, help="Output dir (default: data/processed/frames/<name>)"
    )
    parser.add_argument("--stride", type=int, default=1, help="Keep every N-th frame")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)

    out = args.out or settings.data_path / "processed" / "frames" / Path(args.source).stem
    paths = extract_frames(args.source, out, stride=args.stride, max_frames=args.max_frames)
    print(f"{len(paths)} frames -> {out}")
    return 0 if paths else 1


if __name__ == "__main__":
    sys.exit(main())
