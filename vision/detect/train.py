"""Fine-tune a COCO-pretrained YOLO model on the merged forklift/person dataset.

    python -m vision.detect.train                                 # full run (use a GPU)
    python -m vision.detect.train --epochs 1 --fraction 0.05 --imgsz 320 --name smoke  # CPU check
    python -m vision.detect.train --name safefloor_v2 --resume    # continue from last.pt

After training, best.pt is evaluated on the held-out test split and metrics.json is
written next to the weights.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from vision.detect.evaluate import evaluate, log_metrics, resolve_device

logger = logging.getLogger("train")


def build_train_args(
    cfg: dict[str, Any], data_yaml: Path, overrides: dict[str, Any]
) -> dict[str, Any]:
    """Merge YAML train section with CLI overrides into Ultralytics kwargs."""
    args = dict(cfg["train"])
    args.update({k: v for k, v in overrides.items() if v is not None})
    args["data"] = str(data_yaml)
    args["device"] = resolve_device(args.get("device", "auto"))
    project = Path(args.get("project", "runs/detect"))
    args["project"] = str(project if project.is_absolute() else PROJECT_ROOT / project)
    return args


def find_last_checkpoint(train_args: dict[str, Any]) -> Path | None:
    """Return runs/<project>/<name>/weights/last.pt if an unfinished run left one."""
    last = Path(train_args["project"]) / train_args["name"] / "weights" / "last.pt"
    return last if last.exists() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for person/forklift detection.")
    parser.add_argument("--config", default="configs/detect_train.yaml")
    parser.add_argument("--model", help="Override starting weights, e.g. yolo11n.pt")
    parser.add_argument(
        "--data", help="Dataset yaml relative to DATA_DIR, e.g. processed/detect_v2/data.yaml"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--fraction", type=float, help="Train on this fraction of train images")
    parser.add_argument("--name", help="Run name under runs/detect/")
    parser.add_argument("--project", help="Folder for runs, e.g. /kaggle/working/runs")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the run named --name from its last.pt if one exists",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    cfg = load_yaml(args.config)
    data_yaml = settings.data_path / (args.data or cfg["data"])
    if not data_yaml.exists():
        logger.error("%s not found. Run: python -m vision.detect.prepare_dataset", data_yaml)
        return 1

    overrides = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "fraction": args.fraction,
        "name": args.name,
        "project": args.project,
    }
    train_args = build_train_args(cfg, data_yaml, overrides)
    if train_args["device"] == "cpu":
        logger.warning(
            "Training on CPU: expect hours per epoch on the full dataset. "
            "Use notebooks/01_train_detector_colab.ipynb for real runs."
        )

    from ultralytics import YOLO

    model_name = args.model or cfg["model"]
    last = find_last_checkpoint(train_args) if args.resume else None
    if last is not None:
        logger.info("Resuming from %s", last)
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        if args.resume:
            logger.info("No last.pt to resume from; starting a new run")
        logger.info("Training %s with %s", model_name, train_args)
        model = YOLO(model_name)
        model.train(**train_args)

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    split = "test" if "test" in load_yaml(data_yaml) else "val"
    metrics = evaluate(
        best, data_yaml, split=split, imgsz=train_args["imgsz"], device=train_args["device"]
    )
    log_metrics(metrics, cfg["target_map50"])
    (save_dir / "metrics.json").write_text(
        json.dumps(
            {"model": model_name, **asdict(metrics), "target_map50": cfg["target_map50"]}, indent=2
        ),
        encoding="utf-8",
    )
    logger.info("Weights: %s", best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
