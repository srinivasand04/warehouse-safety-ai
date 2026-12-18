"""Run a detector over a video and write an annotated copy, reporting FPS.

    python -m vision.detect.predict data/raw/videos/warehouse_sample.mp4 \
        --weights runs/detect/safefloor_v1/weights/best.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from core.config import PROJECT_ROOT, get_settings
from core.logging import setup_logging
from vision.detect.evaluate import resolve_device
from vision.io.video import VideoReader

logger = logging.getLogger("predict")


def annotate_video(
    source: str | Path,
    weights: str | Path,
    out_path: Path,
    *,
    conf: float = 0.35,
    imgsz: int = 640,
    device: str | int = "auto",
    max_frames: int | None = None,
) -> tuple[int, float]:
    """Returns (frames processed, average inference FPS)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dev = resolve_device(device)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n, infer_time = 0, 0.0
    with VideoReader(source) as reader:
        info = reader.info
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (info.width, info.height)
        )
        try:
            for frame in reader.frames(max_frames=max_frames):
                t0 = time.perf_counter()
                result = model.predict(
                    frame.image, conf=conf, imgsz=imgsz, device=dev, verbose=False
                )[0]
                infer_time += time.perf_counter() - t0
                writer.write(result.plot())
                n += 1
        finally:
            writer.release()
    fps = n / infer_time if infer_time else 0.0
    return n, fps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate a video with detections.")
    parser.add_argument("source")
    parser.add_argument("--weights", default="runs/detect/safefloor_v1/weights/best.pt")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)

    setup_logging(get_settings().log_level)
    weights = Path(args.weights)
    # A bare name like "yolo11s.pt" is a pretrained model Ultralytics downloads itself;
    # a path must already exist.
    if len(weights.parts) > 1:
        if not weights.is_absolute():
            weights = PROJECT_ROOT / weights
        if not weights.exists():
            logger.error(
                "Weights not found: %s\n  Train first (notebooks/01_train_detector_colab.ipynb) "
                "and unzip safefloor_v1.zip into runs/detect/, or try a COCO model: "
                "--weights yolo11s.pt",
                weights,
            )
            return 1
    out = args.out or PROJECT_ROOT / "outputs" / f"{Path(args.source).stem}_det.mp4"
    n, fps = annotate_video(
        args.source,
        weights,
        out,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        max_frames=args.max_frames,
    )
    logger.info("Annotated %d frames -> %s (inference %.1f FPS)", n, out, fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
