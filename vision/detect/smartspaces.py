"""Turn NVIDIA PhysicalAI-SmartSpaces warehouse videos into a labelled YOLO dataset.

Each scene ships `ground_truth.json`: for every frame, every object with its type and a
visible 2D box per camera. We sample frames from a few cameras per scene, keep the object
types we detect (Person, Forklift), and write YOLO labels. These are real labels from the
simulator, not model guesses, and they cover the case v2 misses: forklifts half hidden by
people in a warehouse.

    python -m vision.detect.smartspaces                  # download + build (use Kaggle/Colab)
    python -m vision.detect.smartspaces --skip-download  # build from files already in raw_dir

Outputs (out_dir): <split>/images|labels, data.yaml, report.json, SOURCES.md and, when
`merge_with` is set, <merged_yaml> = this dataset + the relabelled Roboflow dataset.

v4 (configs/smartspaces_v4.yaml) adds forklift-focused TRAIN sampling: pick the cameras
that see forklifts most, take forklift frames often and other frames rarely. Val/test
sampling is unchanged, so test scores stay comparable with v3.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class SmartSpacesConfig:
    data_root: Path
    repo_id: str
    root: str
    raw_dir: Path
    out_dir: Path
    target_classes: list[str]
    class_map: dict[str, str]
    splits: dict[str, list[str]]
    cameras_per_scene: int = 4
    test_cameras: list[str] = field(default_factory=list)
    frame_step_s: float = 2.0
    min_box_px: int = 8
    max_side: int = 1280
    jpeg_quality: int = 90
    merge_with: Path | None = None
    merged_yaml: str = "data_v3.yaml"
    # Forklift-focused sampling for the TRAIN split (v4). Off (None) = every frame_step_s.
    train_camera_pick: str = "spread"  # spread | forklift (cameras that see forklifts most)
    forklift_step_s: float | None = None  # frames with a visible forklift, one every N s
    background_step_s: float | None = None  # frames without one, one every N s
    min_forklift_px: int = 24  # a forklift counts as "visible" if its box is at least this big
    delete_raw_after_use: bool = False  # free disk on Kaggle: drop each video/GT once used
    train_cameras_per_scene: int | None = None  # None = cameras_per_scene

    def __post_init__(self) -> None:
        unknown = set(self.class_map.values()) - set(self.target_classes)
        if unknown:
            raise ValueError(f"class_map targets {sorted(unknown)} are not in target_classes")
        if set(self.splits) - set(SPLITS):
            raise ValueError(f"splits must be among {SPLITS}, got {sorted(self.splits)}")
        scenes = [s for names in self.splits.values() for s in names]
        if len(scenes) != len(set(scenes)):
            raise ValueError("A scene may appear in only one split (no train/test leakage)")
        if self.frame_step_s <= 0 or self.cameras_per_scene < 1:
            raise ValueError("frame_step_s must be > 0 and cameras_per_scene >= 1")
        if self.train_camera_pick not in ("spread", "forklift"):
            raise ValueError("train_camera_pick must be 'spread' or 'forklift'")
        if (self.forklift_step_s is None) != (self.background_step_s is None):
            raise ValueError("Set both forklift_step_s and background_step_s, or neither")
        if self.forklift_step_s is not None and (
            self.forklift_step_s <= 0 or (self.background_step_s or 0) <= 0
        ):
            raise ValueError("forklift_step_s and background_step_s must be > 0")

    @property
    def forklift_types(self) -> set[str]:
        """Dataset object types that map to the 'forklift' class."""
        return {k for k, v in self.class_map.items() if v == "forklift"}

    @property
    def forklift_focus(self) -> bool:
        return self.forklift_step_s is not None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], data_root: Path) -> SmartSpacesConfig:
        known = {
            "repo_id", "root", "raw_dir", "out_dir", "target_classes", "class_map", "splits",
            "cameras_per_scene", "test_cameras", "frame_step_s", "min_box_px", "max_side",
            "jpeg_quality", "merge_with", "merged_yaml", "train_camera_pick", "forklift_step_s",
            "background_step_s", "min_forklift_px", "delete_raw_after_use",
            "train_cameras_per_scene",
        }  # fmt: skip
        extra = set(cfg) - known
        if extra:
            raise ValueError(f"Unknown smartspaces config keys: {sorted(extra)}")
        merge = cfg.get("merge_with")
        fk_step, bg_step = cfg.get("forklift_step_s"), cfg.get("background_step_s")
        return cls(
            data_root=data_root,
            repo_id=cfg["repo_id"],
            root=cfg["root"].strip("/"),
            raw_dir=data_root / cfg["raw_dir"],
            out_dir=data_root / cfg["out_dir"],
            target_classes=[c.lower() for c in cfg["target_classes"]],
            class_map={str(k): str(v).lower() for k, v in cfg["class_map"].items()},
            splits={k: list(v) for k, v in cfg["splits"].items()},
            cameras_per_scene=int(cfg.get("cameras_per_scene", 4)),
            test_cameras=list(cfg.get("test_cameras", [])),
            frame_step_s=float(cfg.get("frame_step_s", 2.0)),
            min_box_px=int(cfg.get("min_box_px", 8)),
            max_side=int(cfg.get("max_side", 1280)),
            jpeg_quality=int(cfg.get("jpeg_quality", 90)),
            merge_with=data_root / merge if merge else None,
            merged_yaml=str(cfg.get("merged_yaml", "data_v3.yaml")),
            train_camera_pick=str(cfg.get("train_camera_pick", "spread")),
            forklift_step_s=float(fk_step) if fk_step is not None else None,
            background_step_s=float(bg_step) if bg_step is not None else None,
            min_forklift_px=int(cfg.get("min_forklift_px", 24)),
            delete_raw_after_use=bool(cfg.get("delete_raw_after_use", False)),
            train_cameras_per_scene=(
                int(cfg["train_cameras_per_scene"]) if cfg.get("train_cameras_per_scene") else None
            ),
        )


# --------------------------------------------------------------------------- pure helpers


def pick_cameras(available: Sequence[str], k: int, required: Sequence[str] = ()) -> list[str]:
    """`required` cameras first (if present), then the rest spread evenly over `available`."""
    avail = sorted(available)
    chosen = [c for c in required if c in avail]
    rest = [c for c in avail if c not in chosen]
    need = max(0, k - len(chosen))
    if need and rest:
        idx = np.linspace(0, len(rest) - 1, num=min(need, len(rest)))
        chosen += [rest[i] for i in sorted({int(round(x)) for x in idx})]
    return chosen


def sample_frames(n_frames: int, fps: float, step_s: float) -> list[int]:
    """Frame indices one every `step_s` seconds (at least every frame)."""
    step = max(1, int(round(fps * step_s)))
    return list(range(0, max(0, n_frames), step))


def forklift_frames(
    gt: dict[str, list[dict[str, Any]]], camera: str, forklift_types: set[str], min_px: int
) -> set[int]:
    """Frame ids where `camera` sees at least one forklift box of at least `min_px` x `min_px`."""
    out: set[int] = set()
    for frame, objects in gt.items():
        for obj in objects:
            if obj.get("object type") not in forklift_types:
                continue
            box = (obj.get("2d bounding box visible") or {}).get(camera)
            if box and box[2] - box[0] >= min_px and box[3] - box[1] >= min_px:
                out.add(int(frame))
                break
    return out


def rank_cameras_by_forklift(available: Sequence[str], counts: dict[str, int], k: int) -> list[str]:
    """Top-k cameras by forklift-visible frame count; cameras that never see one come last."""
    seeing = sorted((c for c in available if counts.get(c, 0) > 0), key=lambda c: (-counts[c], c))
    chosen = seeing[:k]
    if len(chosen) < k:  # not enough forklift cameras: fill with an even spread of the rest
        chosen += pick_cameras([c for c in available if c not in chosen], k - len(chosen))
    return chosen


def select_frames(
    n_frames: int,
    fps: float,
    with_forklift: set[int],
    forklift_step_s: float,
    background_step_s: float,
) -> list[int]:
    """Forklift frames on a fine grid + all other frames on a coarse grid (more forklift share)."""
    fine = (i for i in sample_frames(n_frames, fps, forklift_step_s) if i in with_forklift)
    coarse = (i for i in sample_frames(n_frames, fps, background_step_s) if i not in with_forklift)
    return sorted({*fine, *coarse})


def frame_labels(
    objects: Iterable[dict[str, Any]],
    camera: str,
    class_map: dict[str, str],
    target_classes: list[str],
    width: int,
    height: int,
    min_box_px: int,
) -> list[str]:
    """YOLO label lines for one camera's view of one ground-truth frame."""
    lines: list[str] = []
    for obj in objects:
        target = class_map.get(obj.get("object type", ""))
        box = (obj.get("2d bounding box visible") or {}).get(camera)
        if target is None or box is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 - x1 < min_box_px or y2 - y1 < min_box_px:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{target_classes.index(target)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- data access


def scene_base(cfg: SmartSpacesConfig) -> Path:
    """Local folder holding scene folders: raw_dir/<root> (mirrors the repo layout)."""
    return cfg.raw_dir / cfg.root


class Fetcher(Protocol):
    def list_cameras(self, scene: str) -> list[str]:
        """Camera names (video stems) available for a scene."""
        ...

    def ground_truth(self, scene: str) -> Path: ...

    def video(self, scene: str, camera: str) -> Path: ...


class HubFetcher:
    """Downloads from the Hugging Face dataset repo (cached in raw_dir)."""

    def __init__(self, cfg: SmartSpacesConfig) -> None:
        from huggingface_hub import HfApi

        self.cfg = cfg
        self.api = HfApi()

    def _get(self, rel: str) -> Path:
        """Download repo file <root>/<rel> to raw_dir/<root>/<rel> (skipped if present)."""
        from huggingface_hub import hf_hub_download

        local = scene_base(self.cfg) / rel
        if local.exists():
            return local
        logger.info("Downloading %s", rel)
        return Path(
            hf_hub_download(
                self.cfg.repo_id,
                f"{self.cfg.root}/{rel}",
                repo_type="dataset",
                local_dir=self.cfg.raw_dir,
            )
        )

    def list_cameras(self, scene: str) -> list[str]:
        items = self.api.list_repo_tree(
            self.cfg.repo_id, path_in_repo=f"{self.cfg.root}/{scene}/videos", repo_type="dataset"
        )
        return sorted(Path(i.path).stem for i in items if i.path.endswith(".mp4"))

    def ground_truth(self, scene: str) -> Path:
        return self._get(f"{scene}/ground_truth.json")

    def video(self, scene: str, camera: str) -> Path:
        return self._get(f"{scene}/videos/{camera}.mp4")


class LocalFetcher:
    """Files already in <base>/<scene>/{ground_truth.json, videos/*.mp4}."""

    def __init__(self, base: Path) -> None:
        self.raw_dir = base

    def list_cameras(self, scene: str) -> list[str]:
        return sorted(p.stem for p in (self.raw_dir / scene / "videos").glob("*.mp4"))

    def ground_truth(self, scene: str) -> Path:
        return self.raw_dir / scene / "ground_truth.json"

    def video(self, scene: str, camera: str) -> Path:
        return self.raw_dir / scene / "videos" / f"{camera}.mp4"


# --------------------------------------------------------------------------- build


@dataclass
class SplitStats:
    images: int = 0
    empty_images: int = 0
    forklift_images: int = 0
    boxes: Counter[str] = field(default_factory=Counter)
    cameras: list[str] = field(default_factory=list)


def build(cfg: SmartSpacesConfig, fetcher: Fetcher) -> dict[str, SplitStats]:
    """Write the dataset; returns per-split stats."""
    if cfg.out_dir.exists():
        shutil.rmtree(cfg.out_dir)
    stats: dict[str, SplitStats] = {}
    for split in SPLITS:
        st = stats[split] = SplitStats()
        img_dir = cfg.out_dir / split / "images"
        lbl_dir = cfg.out_dir / split / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        focus = split == "train" and cfg.forklift_focus
        k = (
            (cfg.train_cameras_per_scene or cfg.cameras_per_scene)
            if split == "train"
            else cfg.cameras_per_scene
        )
        for scene in cfg.splits.get(split, []):
            available = fetcher.list_cameras(scene)
            if not available:
                logger.warning("[%s] no cameras found, skipped", scene)
                continue
            gt_path = fetcher.ground_truth(scene)
            with gt_path.open(encoding="utf-8") as f:
                gt: dict[str, list[dict[str, Any]]] = json.load(f)
            fk = (
                {
                    c: forklift_frames(gt, c, cfg.forklift_types, cfg.min_forklift_px)
                    for c in available
                }
                if focus or (split == "train" and cfg.train_camera_pick == "forklift")
                else {}
            )
            if split == "train" and cfg.train_camera_pick == "forklift":
                counts = {c: len(v) for c, v in fk.items()}
                cameras = rank_cameras_by_forklift(available, counts, k)
                logger.info(
                    "[%s/%s] cameras %s (forklift frames %s)",
                    split, scene, cameras, [counts[c] for c in cameras],
                )  # fmt: skip
            else:
                required = cfg.test_cameras if split == "test" else []
                cameras = pick_cameras(available, k, required)
                logger.info("[%s/%s] cameras %s", split, scene, cameras)
            for cam in cameras:
                video = fetcher.video(scene, cam)
                _write_camera(
                    cfg, scene, cam, video, gt, img_dir, lbl_dir, st,
                    with_forklift=fk.get(cam, set()) if focus else None,
                )  # fmt: skip
                st.cameras.append(f"{scene}/{cam}")
                if cfg.delete_raw_after_use:
                    video.unlink(missing_ok=True)
            del gt, fk
            if cfg.delete_raw_after_use:
                gt_path.unlink(missing_ok=True)
        logger.info(
            "[%s] %d images (%d empty, %d with a forklift), boxes %s",
            split, st.images, st.empty_images, st.forklift_images, dict(st.boxes),
        )  # fmt: skip
    write_data_yaml(cfg, stats)
    if cfg.merge_with is not None:
        write_merged_yaml(cfg, stats)
    (cfg.out_dir / "report.json").write_text(
        json.dumps({k: {**asdict(v), "boxes": dict(v.boxes)} for k, v in stats.items()}, indent=2),
        encoding="utf-8",
    )
    (cfg.out_dir / "SOURCES.md").write_text(
        "# Sources\n\n- NVIDIA PhysicalAI-SmartSpaces (CC BY 4.0): "
        f"https://huggingface.co/datasets/{cfg.repo_id} ({cfg.root})\n",
        encoding="utf-8",
    )
    return stats


def _write_camera(
    cfg: SmartSpacesConfig,
    scene: str,
    cam: str,
    video: Path,
    gt: dict[str, list[dict[str, Any]]],
    img_dir: Path,
    lbl_dir: Path,
    st: SplitStats,
    with_forklift: set[int] | None = None,
) -> None:
    """Cut frames of one camera. `with_forklift` set = forklift-focused sampling (v4)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if with_forklift is None:
        wanted = set(sample_frames(n, fps, cfg.frame_step_s))
    else:
        assert cfg.forklift_step_s is not None and cfg.background_step_s is not None
        wanted = set(
            select_frames(n, fps, with_forklift, cfg.forklift_step_s, cfg.background_step_s)
        )
    tag = f"ss_{scene.replace('Warehouse_', 'W')}_{cam.replace('Camera_', 'C')}"
    missing = sum(1 for i in wanted if str(i) not in gt)
    if missing:
        logger.warning("[%s/%s] %d sampled frames have no ground truth", scene, cam, missing)
    reviewed = False
    try:
        for i in range(n):
            if i not in wanted:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            lines = frame_labels(
                gt.get(str(i), []), cam, cfg.class_map, cfg.target_classes, w, h, cfg.min_box_px
            )
            stem = f"{tag}_f{i:06d}"
            cv2.imwrite(
                str(img_dir / f"{stem}.jpg"),
                resize_max_side(img, cfg.max_side),
                [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality],
            )
            (lbl_dir / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            if lines and not reviewed:  # one image per camera to check boxes line up by eye
                _write_review(img, lines, cfg.out_dir / "review" / f"{stem}.jpg", cfg.max_side)
                reviewed = True
            st.images += 1
            st.empty_images += not lines
            fk_id = (
                str(cfg.target_classes.index("forklift"))
                if "forklift" in cfg.target_classes
                else None
            )
            st.forklift_images += any(ln.split()[0] == fk_id for ln in lines)
            st.boxes.update(cfg.target_classes[int(ln.split()[0])] for ln in lines)
    finally:
        cap.release()


def _write_review(img: np.ndarray, lines: list[str], path: Path, max_side: int) -> None:
    """Draw label boxes (green = person, red = forklift) for a visual check."""
    out = img.copy()
    h, w = out.shape[:2]
    for ln in lines:
        c, cx, cy, bw, bh = ln.split()
        x1, y1 = int((float(cx) - float(bw) / 2) * w), int((float(cy) - float(bh) / 2) * h)
        x2, y2 = int((float(cx) + float(bw) / 2) * w), int((float(cy) + float(bh) / 2) * h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0) if c == "0" else (0, 0, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), resize_max_side(out, max_side))


def write_data_yaml(cfg: SmartSpacesConfig, stats: dict[str, SplitStats]) -> Path:
    data: dict[str, Any] = {"path": str(cfg.out_dir.resolve())}
    data.update({s: f"{s}/images" for s in SPLITS if stats[s].images})
    data["names"] = dict(enumerate(cfg.target_classes))
    path = cfg.out_dir / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def write_merged_yaml(cfg: SmartSpacesConfig, stats: dict[str, SplitStats]) -> Path:
    """Merged yaml: train/val = both datasets; test = warehouse scenes only (what we deploy on)."""
    assert cfg.merge_with is not None
    other_yaml = cfg.merge_with / "data.yaml"
    if not other_yaml.exists():
        raise FileNotFoundError(f"{other_yaml} not found: build it first (vision.detect.relabel)")
    other = yaml.safe_load(other_yaml.read_text(encoding="utf-8"))
    names = other["names"]
    names = [names[k] for k in sorted(names, key=int)] if isinstance(names, dict) else names
    if [str(n).lower() for n in names] != cfg.target_classes:
        raise ValueError(f"Class order differs: {names} vs {cfg.target_classes}")
    other_root = Path(other.get("path") or cfg.merge_with)
    ours = cfg.out_dir.resolve()

    def paths(split: str) -> list[str]:
        out = [str(other_root / other[split])] if other.get(split) else []
        if stats[split].images:
            out.append(str(ours / split / "images"))
        return out

    data: dict[str, Any] = {"train": paths("train"), "val": paths("val")}
    if stats["test"].images:
        data["test"] = str(ours / "test" / "images")
    data["names"] = dict(enumerate(cfg.target_classes))
    path = cfg.out_dir / cfg.merged_yaml
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    logger.info("Combined dataset: %s", path)
    return path


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from core.config import get_settings, load_yaml
    from core.logging import setup_logging

    parser = argparse.ArgumentParser(description="Build a YOLO dataset from SmartSpaces GT.")
    parser.add_argument("--config", default="configs/smartspaces.yaml")
    parser.add_argument("--skip-download", action="store_true", help="Use files already in raw_dir")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    cfg = SmartSpacesConfig.from_dict(load_yaml(args.config), settings.data_path)
    fetcher: Fetcher = LocalFetcher(scene_base(cfg)) if args.skip_download else HubFetcher(cfg)
    stats = build(cfg, fetcher)
    if not stats["train"].images:
        logger.error("No training images were written")
        return 1
    logger.info("Dataset: %s", cfg.out_dir / "data.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
