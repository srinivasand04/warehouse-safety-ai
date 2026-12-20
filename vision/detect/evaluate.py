"""Evaluate trained YOLO weights on a dataset split and report per-class AP.

python -m vision.detect.evaluate runs/detect/safefloor_v1/weights/best.pt --split test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from core.config import get_settings, load_yaml
from core.logging import setup_logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionMetrics:
    split: str
    map50: float
    map50_95: float
    precision: float
    recall: float
    ap50_per_class: dict[str, float]

    def meets(self, target_map50: float) -> bool:
        return self.map50 >= target_map50


def resolve_device(device: str | int) -> str | int:
    """'auto' -> first CUDA GPU, else Apple MPS, else CPU."""
    if str(device) != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(
    weights: str | Path,
    data_yaml: str | Path,
    *,
    split: str = "test",
    imgsz: int = 640,
    device: str | int = "auto",
    batch: int = 16,
) -> DetectionMetrics:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    res = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=resolve_device(device),
        plots=False,
        verbose=False,
    )
    box = res.box
    names = res.names
    per_class = {
        names[int(c)]: float(ap) for c, ap in zip(box.ap_class_index, box.ap50, strict=True)
    }
    return DetectionMetrics(
        split=split,
        map50=float(box.map50),
        map50_95=float(box.map),
        precision=float(box.mp),
        recall=float(box.mr),
        ap50_per_class=per_class,
    )


def log_metrics(m: DetectionMetrics, target_map50: float) -> None:
    logger.info(
        "[%s] mAP50=%.3f  mAP50-95=%.3f  P=%.3f  R=%.3f",
        m.split,
        m.map50,
        m.map50_95,
        m.precision,
        m.recall,
    )
    for cls, ap in m.ap50_per_class.items():
        logger.info("    %-10s AP50=%.3f", cls, ap)
    verdict = "PASS" if m.meets(target_map50) else "FAIL"
    logger.info("Target mAP50 >= %.2f: %s", target_map50, verdict)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO weights.")
    parser.add_argument("weights")
    parser.add_argument("--config", default="configs/detect_train.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data", help="Dataset yaml relative to DATA_DIR (default: from config)")
    parser.add_argument("--out", type=Path, help="Write metrics JSON here")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    cfg = load_yaml(args.config)
    metrics = evaluate(
        args.weights,
        settings.data_path / (args.data or cfg["data"]),
        split=args.split,
        imgsz=cfg["train"]["imgsz"],
        device=cfg["train"]["device"],
    )
    log_metrics(metrics, cfg["target_map50"])
    if args.out:
        args.out.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
