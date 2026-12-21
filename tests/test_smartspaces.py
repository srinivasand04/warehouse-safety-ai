from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from vision.detect.smartspaces import (
    LocalFetcher,
    SmartSpacesConfig,
    build,
    frame_labels,
    pick_cameras,
    sample_frames,
)

CLASSES = ["person", "forklift"]
CMAP = {"Person": "person", "Forklift": "forklift"}


def _cfg(tmp: Path, **kw) -> SmartSpacesConfig:
    base = {
        "repo_id": "x/y",
        "root": "MTMC/train",
        "raw_dir": "raw",
        "out_dir": "out",
        "target_classes": CLASSES,
        "class_map": CMAP,
        "splits": {"train": ["Warehouse_000"], "test": ["Warehouse_001"]},
        "cameras_per_scene": 1,
        "test_cameras": ["Camera_0001"],
        "frame_step_s": 1.0,
        "min_box_px": 4,
        "max_side": 64,
    }
    base.update(kw)
    return SmartSpacesConfig.from_dict(base, tmp)


def test_pick_cameras_required_first_then_spread() -> None:
    cams = [f"Camera_{i:04d}" for i in range(10)]
    assert pick_cameras(cams, 3, ["Camera_0005"]) == ["Camera_0005", "Camera_0000", "Camera_0009"]
    assert len(pick_cameras(cams, 4)) == 4
    assert pick_cameras(cams[:2], 5) == cams[:2]
    assert pick_cameras(cams, 2, ["Camera_9999"]) == ["Camera_0000", "Camera_0009"]


def test_sample_frames() -> None:
    assert sample_frames(100, 30.0, 1.0) == [0, 30, 60, 90]
    assert sample_frames(5, 30.0, 0.001) == [0, 1, 2, 3, 4]
    assert sample_frames(0, 30.0, 1.0) == []


def test_frame_labels_maps_clips_and_filters() -> None:
    objects = [
        {"object type": "Person", "2d bounding box visible": {"C": [10, 10, 30, 50]}},
        {"object type": "Forklift", "2d bounding box visible": {"C": [80, 0, 120, 40]}},  # clipped
        {"object type": "NovaCarter", "2d bounding box visible": {"C": [0, 0, 50, 50]}},  # ignored
        {"object type": "Person", "2d bounding box visible": {"other": [0, 0, 50, 50]}},  # not here
        {"object type": "Person", "2d bounding box visible": {"C": [0, 0, 3, 50]}},  # sliver
    ]
    lines = frame_labels(objects, "C", CMAP, CLASSES, width=100, height=100, min_box_px=8)
    assert lines == [
        "0 0.200000 0.300000 0.200000 0.400000",
        "1 0.900000 0.200000 0.200000 0.400000",
    ]


def test_config_rejects_scene_in_two_splits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only one split"):
        _cfg(tmp_path, splits={"train": ["W"], "test": ["W"]})


def test_config_rejects_unknown_key_and_class(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown"):
        _cfg(tmp_path, bogus=1)
    with pytest.raises(ValueError, match="not in target_classes"):
        _cfg(tmp_path, class_map={"Person": "pallet"})


def _make_scene(base: Path, scene: str, cams: list[str], frames: int = 60) -> None:
    (base / scene / "videos").mkdir(parents=True)
    gt: dict[str, list] = {}
    vis = "2d bounding box visible"
    person = {"object type": "Person", vis: {c: [20, 20, 60, 100] for c in cams}}
    forklift = {"object type": "Forklift", vis: {cams[0]: [100, 40, 180, 110]}}
    for i in range(frames):
        gt[str(i)] = [person, forklift]
    (base / scene / "ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    for c in cams:
        path = str(base / scene / "videos" / f"{c}.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (200, 120))
        for _ in range(frames):
            vw.write(np.full((120, 200, 3), 90, np.uint8))
        vw.release()


def test_build_end_to_end_with_merge(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, merge_with="other")
    base = tmp_path / "raw" / "MTMC" / "train"
    _make_scene(base, "Warehouse_000", ["Camera_0000", "Camera_0003"])
    _make_scene(base, "Warehouse_001", ["Camera_0000", "Camera_0001"])
    other = tmp_path / "other"
    for s in ("train", "val"):
        (other / s / "images").mkdir(parents=True)
    (other / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": str(other), "train": "train/images", "val": "val/images",
             "names": {0: "person", 1: "forklift"}}
        ),
        encoding="utf-8",
    )  # fmt: skip

    stats = build(cfg, LocalFetcher(base))

    assert stats["train"].images == 2  # 60 frames @ 30 fps, one per second, one camera
    assert stats["train"].cameras == ["Warehouse_000/Camera_0000"]
    assert stats["test"].cameras == ["Warehouse_001/Camera_0001"]  # required test camera
    assert stats["train"].boxes == {"person": 2, "forklift": 2}
    assert stats["test"].boxes == {"person": 2}  # forklift only visible in Camera_0000
    img = cv2.imread(str(next((tmp_path / "out" / "train" / "images").glob("*.jpg"))))
    assert max(img.shape[:2]) == 64  # downscaled
    names = sorted(p.name for p in (tmp_path / "out" / "train" / "labels").iterdir())
    assert names == ["ss_W000_C0000_f000000.txt", "ss_W000_C0000_f000030.txt"]
    assert list((tmp_path / "out" / "review").glob("*.jpg"))

    merged = yaml.safe_load((tmp_path / "out" / "data_v3.yaml").read_text(encoding="utf-8"))
    assert merged["train"] == [
        str(other / "train/images"),
        str((tmp_path / "out" / "train" / "images").resolve()),
    ]
    assert merged["val"] == [str(other / "val/images")]  # no val scenes here
    assert merged["test"].endswith("test" + ("\\" if "\\" in merged["test"] else "/") + "images")
    assert merged["names"] == {0: "person", 1: "forklift"}


def test_merge_rejects_different_class_order(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, merge_with="other")
    base = tmp_path / "raw" / "MTMC" / "train"
    _make_scene(base, "Warehouse_000", ["Camera_0000"])
    _make_scene(base, "Warehouse_001", ["Camera_0001"])
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "data.yaml").write_text(
        yaml.safe_dump({"train": "t", "val": "v", "names": ["forklift", "person"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Class order"):
        build(cfg, LocalFetcher(base))
