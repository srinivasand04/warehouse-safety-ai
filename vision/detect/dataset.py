"""Download Roboflow datasets and merge them into one clean YOLO dataset.

Pipeline: download (per source) -> remap classes -> dedup across splits -> write
          (data/raw/roboflow/<name>/  ->  data/processed/detect/)

YOLO label format: one line per box, "class_id cx cy w h", coordinates normalised to [0, 1].
"""

from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Roboflow calls the validation split "valid"; Ultralytics convention is "val".
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
SPLIT_ORDER = ("train", "val", "test")  # dedup keeps the first copy, so train wins


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class SourceSpec:
    name: str
    workspace: str
    project: str
    version: int
    class_map: dict[str, str | None]
    license: str = ""
    url: str = ""


@dataclass(frozen=True)
class DatasetConfig:
    target_classes: list[str]
    raw_dir: Path
    out_dir: Path
    sources: list[SourceSpec]
    export_format: str = "yolov8"
    dedup_enabled: bool = True
    hamming_threshold: int = 4

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], data_root: Path) -> DatasetConfig:
        sources = [
            SourceSpec(
                name=s["name"],
                workspace=s["workspace"],
                project=s["project"],
                version=int(s["version"]),
                class_map={
                    str(k).lower(): (v.lower() if v else None) for k, v in s["class_map"].items()
                },
                license=s.get("license", ""),
                url=s.get("url", ""),
            )
            for s in cfg["sources"]
        ]
        names = [s.name for s in sources]
        if len(names) != len(set(names)):
            raise ValueError(f"Source names must be unique: {names}")
        dedup = cfg.get("dedup", {})
        return cls(
            target_classes=[c.lower() for c in cfg["target_classes"]],
            raw_dir=data_root / cfg.get("raw_dir", "raw/roboflow"),
            out_dir=data_root / cfg.get("out_dir", "processed/detect"),
            sources=sources,
            export_format=cfg.get("export_format", "yolov8"),
            dedup_enabled=bool(dedup.get("enabled", True)),
            hamming_threshold=int(dedup.get("hamming_threshold", 4)),
        )


# --------------------------------------------------------------------------- download


def download_source(spec: SourceSpec, raw_dir: Path, api_key: str, fmt: str = "yolov8") -> Path:
    """Download one Roboflow dataset version (skipped if already on disk)."""
    dest = raw_dir / spec.name
    if (dest / "data.yaml").exists():
        logger.info("[%s] already downloaded at %s", spec.name, dest)
        return dest
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY is empty. Add it to .env (see README, Step 1).")

    from roboflow import Roboflow  # lazy: heavy import, only needed for download

    logger.info("[%s] downloading %s/%s v%d", spec.name, spec.workspace, spec.project, spec.version)
    rf = Roboflow(api_key=api_key)
    version = rf.workspace(spec.workspace).project(spec.project).version(spec.version)
    version.download(fmt, location=str(dest), overwrite=False)
    if not (dest / "data.yaml").exists():
        raise RuntimeError(f"[{spec.name}] download finished but {dest}/data.yaml is missing")
    return dest


# --------------------------------------------------------------------------- remap


def read_source_names(source_dir: Path) -> list[str]:
    """Class names from a Roboflow/YOLO data.yaml (list or {id: name} form), lower-cased."""
    with (source_dir / "data.yaml").open(encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n).lower() for n in names]


def build_id_map(
    source_names: list[str], class_map: dict[str, str | None], target_classes: list[str]
) -> dict[int, int | None]:
    """Source class id -> target class id (None = drop). Fails on unmapped classes."""
    missing = [n for n in source_names if n not in class_map]
    if missing:
        raise ValueError(f"Classes {missing} are not in class_map; map them or set them to null")
    target_idx = {name: i for i, name in enumerate(target_classes)}
    return {
        i: (target_idx.get(class_map[n]) if class_map[n] is not None else None)
        for i, n in enumerate(source_names)
    }


def remap_label_lines(lines: Iterable[str], id_map: dict[int, int | None]) -> list[str]:
    """Rewrite YOLO label lines with new class ids; drop boxes whose class maps to None."""
    out: list[str] = []
    for raw in lines:
        parts = raw.split()
        if not parts:
            continue
        if len(parts) != 5:
            # Polygon (segmentation) labels: convert to a bounding box.
            coords = np.array(parts[1:], dtype=float).reshape(-1, 2)
            (x0, y0), (x1, y1) = coords.min(0), coords.max(0)
            parts = [
                parts[0],
                *(f"{v:.6f}" for v in ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)),
            ]
        new_id = id_map.get(int(float(parts[0])))
        if new_id is not None:
            out.append(" ".join([str(new_id), *parts[1:]]))
    return out


# --------------------------------------------------------------------------- dedup


def dhash(image_path: Path, size: int = 8) -> int | None:
    """64-bit difference hash: robust to resizing/compression, not to flips or crops."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


class NearDuplicateIndex:
    """Keeps seen hashes; `seen()` is True if any stored hash is within the Hamming threshold."""

    def __init__(self, threshold: int) -> None:
        self.threshold = threshold
        self._hashes = np.empty(0, dtype=np.uint64)

    def seen(self, h: int) -> bool:
        if self._hashes.size == 0:
            return False
        xor = np.bitwise_xor(self._hashes, np.uint64(h))
        dist = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        return bool((dist <= self.threshold).any())

    def add(self, h: int) -> None:
        self._hashes = np.append(self._hashes, np.uint64(h))


# --------------------------------------------------------------------------- merge


@dataclass
class MergeStats:
    images: Counter[str] = field(default_factory=Counter)  # split -> n images
    instances: dict[str, Counter[str]] = field(default_factory=dict)  # split -> class -> n
    duplicates: Counter[str] = field(default_factory=Counter)  # split -> n dropped
    unreadable: int = 0
    per_source: Counter[str] = field(default_factory=Counter)  # source -> n images kept

    def to_dict(self) -> dict[str, Any]:
        return {
            "images": dict(self.images),
            "instances": {k: dict(v) for k, v in self.instances.items()},
            "duplicates_dropped": dict(self.duplicates),
            "unreadable_images": self.unreadable,
            "images_per_source": dict(self.per_source),
        }


def _iter_split_images(source_dir: Path) -> Iterable[tuple[str, Path, Path]]:
    """Yield (normalised split, image path, label path) for one downloaded source."""
    for split_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        split = SPLIT_ALIASES.get(split_dir.name.lower())
        if split is None or not (split_dir / "images").is_dir():
            continue
        for img in sorted((split_dir / "images").iterdir()):
            if img.suffix.lower() in IMAGE_EXTS:
                yield split, img, split_dir / "labels" / f"{img.stem}.txt"


def merge_sources(cfg: DatasetConfig, source_dirs: dict[str, Path]) -> MergeStats:
    """Merge downloaded sources into cfg.out_dir. Rebuilds the output from scratch."""
    if cfg.out_dir.exists():
        shutil.rmtree(cfg.out_dir)
    stats = MergeStats(instances={s: Counter() for s in SPLIT_ORDER})
    index = NearDuplicateIndex(cfg.hamming_threshold)

    # Collect everything first so we can process train -> val -> test across all sources.
    items: list[tuple[str, SourceSpec, dict[int, int | None], Path, Path]] = []
    for spec in cfg.sources:
        src = source_dirs[spec.name]
        id_map = build_id_map(read_source_names(src), spec.class_map, cfg.target_classes)
        items.extend((split, spec, id_map, img, lbl) for split, img, lbl in _iter_split_images(src))
    items.sort(key=lambda t: SPLIT_ORDER.index(t[0]))

    for split, spec, id_map, img, lbl in items:
        if cfg.dedup_enabled:
            h = dhash(img)
            if h is None:
                stats.unreadable += 1
                continue
            if index.seen(h):
                stats.duplicates[split] += 1
                continue
            index.add(h)

        lines = lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else []
        new_lines = remap_label_lines(lines, id_map)

        out_img = cfg.out_dir / split / "images" / f"{spec.name}_{img.name}"
        out_lbl = cfg.out_dir / split / "labels" / f"{spec.name}_{img.stem}.txt"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out_img)
        # Images with no remaining boxes are kept as negatives (empty label file).
        out_lbl.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

        stats.images[split] += 1
        stats.per_source[spec.name] += 1
        for line in new_lines:
            stats.instances[split][cfg.target_classes[int(line.split()[0])]] += 1

    if stats.images["train"] == 0 or stats.images["val"] == 0:
        raise RuntimeError(f"Merged dataset needs train and val images, got {dict(stats.images)}")
    write_data_yaml(cfg, stats)
    (cfg.out_dir / "stats.json").write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")
    write_attribution(cfg)
    return stats


def write_data_yaml(cfg: DatasetConfig, stats: MergeStats) -> Path:
    """Ultralytics dataset file. Absolute `path` so training works from any cwd."""
    data: dict[str, Any] = {
        "path": str(cfg.out_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": dict(enumerate(cfg.target_classes)),
    }
    if stats.images["test"]:
        data["test"] = "test/images"
    path = cfg.out_dir / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def write_attribution(cfg: DatasetConfig) -> None:
    """CC BY requires attribution; keep it next to the data."""
    lines = ["# Dataset sources", ""]
    lines += [
        f"- {s.name}: {s.url or s.workspace + '/' + s.project} v{s.version} ({s.license})"
        for s in cfg.sources
    ]
    (cfg.out_dir / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
