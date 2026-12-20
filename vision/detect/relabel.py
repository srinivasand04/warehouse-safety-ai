"""Find and fill in missing person labels with a COCO "teacher" model (pseudo-labelling).

Why: the merged Step 1 dataset has many images with people in them but no person box.
The detector learns "people are background" from those images. A large COCO-pretrained
YOLO already knows people well, so we use it to:

  1. audit:  count teacher person boxes that match no ground-truth person (per source)
  2. fix:    add confident unmatched boxes as labels; grey out doubtful ones
             (YOLO has no "ignore" box, so an unlabelled person is removed from the pixels
             instead; areas inside a kept label are never greyed out)

Forklifts are not in COCO, so missing forklift labels cannot be fixed this way.

    python -m vision.detect.relabel                 # processed/detect -> processed/detect_v2
    python -m vision.detect.relabel --audit-only    # report only, write nothing but the report
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import yaml

from vision.detect.dataset import IMAGE_EXTS, SPLIT_ORDER

logger = logging.getLogger(__name__)

COCO_PERSON = 0
DOUBTFUL_POLICIES = ("mask", "drop", "keep")


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class RelabelConfig:
    src_dir: Path
    out_dir: Path
    teacher: str = "yolo11x.pt"
    imgsz: int = 960
    batch: int = 16
    device: str | int = "auto"
    conf_add: float = 0.5  # unmatched teacher box >= this -> new person label
    conf_doubt: float = 0.25  # unmatched box in [conf_doubt, conf_add) -> doubtful
    match_iou: float = 0.4  # teacher box matches a GT person if IoU >= this
    min_box_px: float = 8.0  # ignore teacher boxes smaller than this (either side)
    doubtful: str = "mask"  # mask = grey out doubtful people, drop = drop image, keep = ignore
    splits: tuple[str, ...] = SPLIT_ORDER
    samples: int = 24  # review images written to out_dir/review/

    def __post_init__(self) -> None:
        if not 0.0 < self.conf_doubt <= self.conf_add <= 1.0:
            raise ValueError("Need 0 < conf_doubt <= conf_add <= 1")
        if not 0.0 < self.match_iou <= 1.0:
            raise ValueError("match_iou must be in (0, 1]")
        if self.doubtful not in DOUBTFUL_POLICIES:
            raise ValueError(f"doubtful must be one of {DOUBTFUL_POLICIES}")
        bad = set(self.splits) - set(SPLIT_ORDER)
        if bad:
            raise ValueError(f"Unknown splits {sorted(bad)}; use {SPLIT_ORDER}")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], data_root: Path) -> RelabelConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"Unknown relabel config keys: {sorted(unknown)}")
        kw = dict(cfg)
        kw["src_dir"] = data_root / kw.get("src_dir", "processed/detect")
        kw["out_dir"] = data_root / kw.get("out_dir", "processed/detect_v2")
        if "splits" in kw:
            kw["splits"] = tuple(kw["splits"])
        return cls(**kw)


# --------------------------------------------------------------------------- geometry


def yolo_to_xyxy(lines: Iterable[str], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLO label lines -> (class ids (N,), pixel boxes (N, 4) as x1 y1 x2 y2)."""
    cls, boxes = [], []
    for raw in lines:
        parts = raw.split()
        if len(parts) != 5:
            continue
        c, cx, cy, w, h = int(float(parts[0])), *map(float, parts[1:])
        cls.append(c)
        boxes.append(
            [
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            ]
        )
    return np.asarray(cls, dtype=int), np.asarray(boxes, dtype=float).reshape(-1, 4)


def xyxy_to_yolo_line(cls_id: int, box: Sequence[float], width: int, height: int) -> str:
    """Pixel box -> YOLO line, clipped to the image."""
    x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    w, h = (x2 - x1) / width, (y2 - y1) / height
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass(frozen=True)
class ImageDecision:
    add: np.ndarray  # (K, 4) boxes to add as person labels
    doubtful: np.ndarray  # (D, 4) unmatched boxes the teacher is unsure about
    matched: int  # teacher boxes that agree with a GT person


def decide(
    gt_person: np.ndarray, teacher_boxes: np.ndarray, teacher_conf: np.ndarray, cfg: RelabelConfig
) -> ImageDecision:
    """Split teacher person boxes into matched / add / doubtful / ignored for one image."""
    teacher_boxes = np.asarray(teacher_boxes, dtype=float).reshape(-1, 4)
    gt_person = np.asarray(gt_person, dtype=float).reshape(-1, 4)
    teacher_conf = np.asarray(teacher_conf, dtype=float)
    sizes = teacher_boxes[:, 2:] - teacher_boxes[:, :2] if len(teacher_boxes) else np.empty((0, 2))
    keep = (teacher_conf >= cfg.conf_doubt) & (sizes.min(axis=1, initial=np.inf) >= cfg.min_box_px)
    boxes, conf = teacher_boxes[keep], teacher_conf[keep]
    if len(gt_person):
        matched_mask = iou_matrix(boxes, gt_person).max(axis=1, initial=0.0) >= cfg.match_iou
    else:
        matched_mask = np.zeros(len(boxes), dtype=bool)
    unmatched = ~matched_mask
    return ImageDecision(
        add=boxes[unmatched & (conf >= cfg.conf_add)],
        doubtful=boxes[unmatched & (conf < cfg.conf_add)],
        matched=int(matched_mask.sum()),
    )


# --------------------------------------------------------------------------- teacher


class Teacher(Protocol):
    """Yields (image path, person boxes xyxy (N, 4), confidences (N,)) for each image."""

    def __call__(self, paths: Sequence[Path]) -> Iterator[tuple[Path, np.ndarray, np.ndarray]]: ...


class YoloTeacher:
    """COCO-pretrained Ultralytics model, person class only."""

    def __init__(self, weights: str, imgsz: int, batch: int, device: str | int, conf: float):
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT

        from vision.detect.evaluate import resolve_device

        dev = resolve_device(device)
        self.model = YOLO(weights)
        self.kw = {
            "imgsz": imgsz,
            "batch": batch,
            "device": dev,
            "conf": conf,
            "classes": [COCO_PERSON],
            "verbose": False,
        }
        if str(dev) not in {"cpu", "mps"}:  # fp16 on CUDA: about half the GPU memory
            # Ultralytics >= 8.4 renamed half=True to quantize=16.
            self.kw["quantize" if "quantize" in DEFAULT_CFG_DICT else "half"] = 16

    def _predict(self, part: Sequence[Path]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Predict one batch of images; on CUDA out-of-memory, halve the batch and retry."""
        import torch

        try:
            # A Python list is loaded as ONE batch whatever `batch` says, so the caller
            # must pass at most `batch` images here.
            out = []
            for res in self.model.predict([str(p) for p in part], stream=True, **self.kw):
                b = res.boxes
                out.append((b.xyxy.cpu().numpy().astype(float), b.conf.cpu().numpy().astype(float)))
            return out
        except torch.OutOfMemoryError:
            if len(part) <= 1:
                raise
            torch.cuda.empty_cache()
            self.kw["batch"] = max(1, len(part) // 2)
            logger.warning("GPU out of memory; retrying with batch=%d", self.kw["batch"])
            half = len(part) // 2
            return self._predict(part[:half]) + self._predict(part[half:])

    def __call__(self, paths: Sequence[Path]) -> Iterator[tuple[Path, np.ndarray, np.ndarray]]:
        i = 0
        while i < len(paths):
            part = paths[i : i + self.kw["batch"]]
            for path, (boxes, conf) in zip(part, self._predict(part), strict=True):
                yield path, boxes, conf
            i += len(part)


# --------------------------------------------------------------------------- run


@dataclass
class SourceStats:
    images: int = 0
    empty_images: int = 0  # no labels at all before relabelling
    gt_persons: int = 0
    teacher_matched: int = 0
    added_persons: int = 0
    images_with_added: int = 0
    doubtful_persons: int = 0
    images_masked: int = 0
    images_dropped: int = 0

    @property
    def missing_rate(self) -> float:
        """Share of the people the teacher sees confidently that had no label."""
        seen = self.teacher_matched + self.added_persons
        return self.added_persons / seen if seen else 0.0


@dataclass
class RelabelReport:
    per_split_source: dict[str, dict[str, SourceStats]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(SourceStats))
    )

    def totals(self) -> dict[str, SourceStats]:
        out: dict[str, SourceStats] = defaultdict(SourceStats)
        for by_source in self.per_split_source.values():
            for name, s in by_source.items():
                t = out[name]
                for k, v in asdict(s).items():
                    setattr(t, k, getattr(t, k) + v)
        return dict(out)

    def to_dict(self) -> dict[str, Any]:
        def row(s: SourceStats) -> dict[str, Any]:
            return {**asdict(s), "missing_rate": round(s.missing_rate, 3)}

        return {
            "per_split": {
                split: {name: row(s) for name, s in sorted(src.items())}
                for split, src in self.per_split_source.items()
            },
            "per_source": {name: row(s) for name, s in sorted(self.totals().items())},
        }


def source_of(image_name: str) -> str:
    """Merged file names are '<source>_<original name>' (see dataset.merge_sources)."""
    return image_name.split("_", 1)[0]


def person_class_id(data_yaml: Path) -> int:
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for idx, name in items:
        if str(name).lower() == "person":
            return int(idx)
    raise ValueError(f"No 'person' class in {data_yaml}")


def _list_images(split_dir: Path) -> list[Path]:
    img_dir = split_dir / "images"
    if not img_dir.is_dir():
        return []
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def mask_regions(img: np.ndarray, regions: np.ndarray, protect: np.ndarray) -> np.ndarray:
    """Fill `regions` (xyxy) with the image's mean colour, except inside `protect` boxes."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in np.clip(np.round(regions), 0, [w, h, w, h]).astype(int):
        mask[y1:y2, x1:x2] = True
    for x1, y1, x2, y2 in np.clip(np.round(protect), 0, [w, h, w, h]).astype(int):
        mask[y1:y2, x1:x2] = False
    out = img.copy()
    out[mask] = (
        img.reshape(-1, img.shape[2] if img.ndim == 3 else 1)
        .mean(axis=0)
        .astype(img.dtype)
        .squeeze()
    )
    return out


def _draw_review(img_path: Path, gt: np.ndarray, d: ImageDecision, out: Path) -> None:
    """Green = existing person label, red = added, yellow = doubtful."""
    img = cv2.imread(str(img_path))
    if img is None:
        return
    for boxes, color in ((gt, (0, 200, 0)), (d.add, (0, 0, 255)), (d.doubtful, (0, 220, 255))):
        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def relabel(cfg: RelabelConfig, teacher: Teacher, *, audit_only: bool = False) -> RelabelReport:
    """Audit cfg.src_dir with the teacher and (unless audit_only) write cfg.out_dir."""
    src_yaml = cfg.src_dir / "data.yaml"
    if not src_yaml.exists():
        raise FileNotFoundError(
            f"{src_yaml} not found. Run: python -m vision.detect.prepare_dataset"
        )
    if cfg.out_dir.resolve() == cfg.src_dir.resolve():
        raise ValueError("out_dir must differ from src_dir; the source dataset is kept as is")
    pid = person_class_id(src_yaml)
    report = RelabelReport()
    review: list[tuple[Path, np.ndarray, ImageDecision, str]] = []

    if not audit_only and cfg.out_dir.exists():
        shutil.rmtree(cfg.out_dir)

    for split in SPLIT_ORDER:
        images = _list_images(cfg.src_dir / split)
        if not images:
            continue
        copy_only = split not in cfg.splits
        preds = iter(()) if copy_only else teacher(images)
        pred_by_path = dict((p, (b, c)) for p, b, c in preds)
        logger.info(
            "[%s] %d images%s", split, len(images), " (copied unchanged)" if copy_only else ""
        )

        for img in images:
            stats = report.per_split_source[split][source_of(img.name)]
            lbl = cfg.src_dir / split / "labels" / f"{img.stem}.txt"
            lines = [
                ln
                for ln in (lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else [])
                if ln.strip()
            ]
            stats.images += 1
            stats.empty_images += int(not lines)
            new_lines = list(lines)
            drop = False
            masked: np.ndarray | None = None

            if not copy_only:
                h, w = _image_hw(img)
                cls, boxes = yolo_to_xyxy(lines, w, h)
                gt = boxes[cls == pid]
                tb, tc = pred_by_path.get(img, (np.empty((0, 4)), np.empty(0)))
                d = decide(gt, tb, tc, cfg)
                stats.gt_persons += len(gt)
                stats.teacher_matched += d.matched
                stats.added_persons += len(d.add)
                stats.images_with_added += int(len(d.add) > 0)
                stats.doubtful_persons += len(d.doubtful)
                new_lines += [xyxy_to_yolo_line(pid, b, w, h) for b in d.add]
                if len(d.doubtful) and cfg.doubtful == "drop":
                    drop = True
                    stats.images_dropped += 1
                elif len(d.doubtful) and cfg.doubtful == "mask":
                    stats.images_masked += 1
                    if not audit_only:
                        protect = np.vstack([boxes, d.add])  # every kept label, any class
                        masked = mask_regions(cv2.imread(str(img)), d.doubtful, protect)
                if len(d.add) or len(d.doubtful):
                    review.append((img, gt, d, split))

            if audit_only or drop:
                continue
            out_img = cfg.out_dir / split / "images" / img.name
            out_lbl = cfg.out_dir / split / "labels" / f"{img.stem}.txt"
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            if masked is None:
                shutil.copy2(img, out_img)
            else:
                cv2.imwrite(str(out_img), masked)
            out_lbl.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

    report_dir = cfg.out_dir if not audit_only else cfg.src_dir.parent / f"{cfg.out_dir.name}_audit"
    report_dir.mkdir(parents=True, exist_ok=True)
    if not audit_only:
        _write_data_yaml(src_yaml, cfg.out_dir)
        for extra in ("SOURCES.md",):
            if (cfg.src_dir / extra).exists():
                shutil.copy2(cfg.src_dir / extra, cfg.out_dir / extra)
    (report_dir / "relabel_report.json").write_text(
        json.dumps({"config": _cfg_dict(cfg), **report.to_dict()}, indent=2), encoding="utf-8"
    )
    rng = random.Random(0)
    for img, gt, d, split in rng.sample(review, min(cfg.samples, len(review))):
        _draw_review(img, gt, d, report_dir / "review" / f"{split}_{img.name}")
    return report


def _image_hw(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    return img.shape[0], img.shape[1]


def _write_data_yaml(src_yaml: Path, out_dir: Path) -> None:
    data = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    data["path"] = str(out_dir.resolve())
    if "test" in data and not (out_dir / "test" / "images").is_dir():
        del data["test"]
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _cfg_dict(cfg: RelabelConfig) -> dict[str, Any]:
    d = asdict(cfg)
    d["src_dir"], d["out_dir"] = str(cfg.src_dir), str(cfg.out_dir)
    d["splits"] = list(cfg.splits)
    return d


def log_report(report: RelabelReport) -> None:
    header = (
        "source",
        "images",
        "empty",
        "gt_pers",
        "added",
        "miss%",
        "doubt",
        "masked",
        "dropped",
    )
    logger.info("%-8s %7s %6s %8s %7s %6s %6s %7s %8s", *header)
    for name, s in sorted(report.totals().items()):
        logger.info(
            "%-8s %7d %6d %8d %7d %5.0f%% %6d %7d %8d",
            name,
            s.images,
            s.empty_images,
            s.gt_persons,
            s.added_persons,
            100 * s.missing_rate,
            s.doubtful_persons,
            s.images_masked,
            s.images_dropped,
        )


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from core.config import get_settings, load_yaml
    from core.logging import setup_logging

    parser = argparse.ArgumentParser(description="Fill missing person labels with a COCO teacher.")
    parser.add_argument("--config", default="configs/relabel.yaml")
    parser.add_argument("--audit-only", action="store_true", help="Report only, write no dataset")
    parser.add_argument("--teacher", help="Override teacher weights, e.g. yolo11l.pt")
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int, help="Teacher batch size (default from config)")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    raw = load_yaml(args.config)
    raw.update(
        {
            k: v
            for k, v in {
                "teacher": args.teacher,
                "device": args.device,
                "batch": args.batch,
            }.items()
            if v
        }
    )
    cfg = RelabelConfig.from_dict(raw, settings.data_path)

    teacher = YoloTeacher(cfg.teacher, cfg.imgsz, cfg.batch, cfg.device, cfg.conf_doubt)
    report = relabel(cfg, teacher, audit_only=args.audit_only)
    log_report(report)
    totals = Counter()
    for s in report.totals().values():
        totals.update(
            {"added": s.added_persons, "masked": s.images_masked, "dropped": s.images_dropped}
        )
    logger.info(
        "Added %d person labels; masked %d images, dropped %d",
        totals["added"],
        totals["masked"],
        totals["dropped"],
    )
    if not args.audit_only:
        logger.info("New dataset: %s  (review images in review/)", cfg.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
