"""Tests for merging Roboflow-style YOLO datasets (no network, no API key)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from vision.detect.dataset import (
    DatasetConfig,
    NearDuplicateIndex,
    build_id_map,
    dhash,
    merge_sources,
    remap_label_lines,
)

TARGET = ["person", "forklift"]


def _write_image(path: Path, seed: int) -> None:
    """Random-noise image: distinct seeds give very different dHashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cv2.imwrite(str(path), rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))


def _make_source(
    root: Path, names: list[str], splits: dict[str, list[tuple[int, list[str]]]]
) -> Path:
    """Fake Roboflow export: data.yaml + <split>/images + <split>/labels."""
    root.mkdir(parents=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": names, "nc": len(names)}))
    for split, items in splits.items():
        for i, (seed, labels) in enumerate(items):
            _write_image(root / split / "images" / f"img{i}.jpg", seed)
            lbl = root / split / "labels" / f"img{i}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("\n".join(labels) + "\n")
    return root


def _cfg(tmp_path: Path, sources: list[dict]) -> DatasetConfig:
    return DatasetConfig.from_dict(
        {"target_classes": TARGET, "raw_dir": "raw", "out_dir": "out", "sources": sources},
        tmp_path,
    )


# ---------------------------------------------------------------- unit


def test_build_id_map_maps_and_drops() -> None:
    id_map = build_id_map(
        ["truck", "forklift", "person"],
        {"truck": None, "forklift": "forklift", "person": "person"},
        TARGET,
    )
    assert id_map == {0: None, 1: 1, 2: 0}


def test_build_id_map_drops_classes_outside_target() -> None:
    id_map = build_id_map(["pallet"], {"pallet": "pallet"}, TARGET)
    assert id_map == {0: None}


def test_build_id_map_rejects_unmapped_class() -> None:
    with pytest.raises(ValueError, match="palletjack"):
        build_id_map(["forklift", "palletjack"], {"forklift": "forklift"}, TARGET)


def test_remap_label_lines() -> None:
    lines = ["0 0.5 0.5 0.2 0.2", "1 0.1 0.1 0.1 0.1", "", "2 0.3 0.3 0.1 0.1"]
    out = remap_label_lines(lines, {0: None, 1: 1, 2: 0})
    assert out == ["1 0.1 0.1 0.1 0.1", "0 0.3 0.3 0.1 0.1"]


def test_remap_converts_polygon_to_box() -> None:
    (line,) = remap_label_lines(["0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6"], {0: 0})
    cls, cx, cy, w, h = line.split()
    assert cls == "0"
    assert [float(v) for v in (cx, cy, w, h)] == pytest.approx([0.2, 0.4, 0.2, 0.4])


def test_dhash_identical_and_resized_images_match(tmp_path: Path) -> None:
    a = tmp_path / "a.jpg"
    _write_image(a, seed=1)
    big = tmp_path / "big.jpg"
    cv2.imwrite(str(big), cv2.resize(cv2.imread(str(a)), (256, 256)))
    other = tmp_path / "other.jpg"
    _write_image(other, seed=2)

    index = NearDuplicateIndex(threshold=4)
    index.add(dhash(a))
    assert index.seen(dhash(big))
    assert not index.seen(dhash(other))


def test_dhash_unreadable_returns_none(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert dhash(bad) is None


def test_config_rejects_duplicate_source_names(tmp_path: Path) -> None:
    src = {"name": "a", "workspace": "w", "project": "p", "version": 1, "class_map": {}}
    with pytest.raises(ValueError, match="unique"):
        _cfg(tmp_path, [src, src])


# ---------------------------------------------------------------- end-to-end merge


def test_merge_two_sources(tmp_path: Path) -> None:
    a = _make_source(
        tmp_path / "raw" / "a",
        ["forklift", "person"],
        {
            "train": [(1, ["0 0.5 0.5 0.2 0.2", "1 0.2 0.2 0.1 0.1"]), (2, ["1 0.5 0.5 0.1 0.1"])],
            "valid": [(3, ["0 0.5 0.5 0.3 0.3"])],
        },
    )
    b = _make_source(
        tmp_path / "raw" / "b",
        ["Truck", "forklift", "person"],
        {
            "train": [(4, ["0 0.5 0.5 0.4 0.4"])],  # truck only -> negative image
            "valid": [(5, ["2 0.4 0.4 0.1 0.2"])],
            "test": [(6, ["1 0.5 0.5 0.2 0.2"])],
        },
    )
    cfg = _cfg(
        tmp_path,
        [
            {
                "name": "a",
                "workspace": "w",
                "project": "a",
                "version": 1,
                "class_map": {"forklift": "forklift", "person": "person"},
            },
            {
                "name": "b",
                "workspace": "w",
                "project": "b",
                "version": 1,
                "class_map": {"Truck": None, "forklift": "forklift", "person": "person"},
            },
        ],
    )

    stats = merge_sources(cfg, {"a": a, "b": b})

    assert dict(stats.images) == {"train": 3, "val": 2, "test": 1}
    assert stats.instances["train"] == {"forklift": 1, "person": 2}
    assert stats.per_source == {"a": 3, "b": 3}

    data = yaml.safe_load((cfg.out_dir / "data.yaml").read_text())
    assert data["names"] == {0: "person", 1: "forklift"}
    assert data["test"] == "test/images"
    assert Path(data["path"]).is_absolute()

    # Source "a" forklift (id 0) must become target forklift (id 1).
    assert (cfg.out_dir / "train/labels/a_img0.txt").read_text().split("\n")[0].startswith("1 ")
    # Truck-only image kept as a negative with an empty label file.
    assert (cfg.out_dir / "train/labels/b_img0.txt").read_text() == ""
    assert json.loads((cfg.out_dir / "stats.json").read_text())["images"]["train"] == 3
    assert (cfg.out_dir / "SOURCES.md").exists()


def test_merge_drops_val_image_duplicated_from_train(tmp_path: Path) -> None:
    """Same picture in two datasets: keep it in train, drop it from val (no test leakage)."""
    a = _make_source(
        tmp_path / "raw" / "a",
        ["person"],
        {
            "train": [(7, ["0 0.5 0.5 0.1 0.1"])],
            "valid": [(8, ["0 0.5 0.5 0.1 0.1"])],
        },
    )
    b = _make_source(
        tmp_path / "raw" / "b",
        ["person"],
        {
            "train": [(9, ["0 0.5 0.5 0.1 0.1"])],
            "valid": [(7, ["0 0.5 0.5 0.1 0.1"])],  # dup of a
        },
    )
    pm = {"person": "person"}
    cfg = _cfg(
        tmp_path,
        [
            {"name": "a", "workspace": "w", "project": "a", "version": 1, "class_map": pm},
            {"name": "b", "workspace": "w", "project": "b", "version": 1, "class_map": pm},
        ],
    )

    stats = merge_sources(cfg, {"a": a, "b": b})

    assert stats.duplicates["val"] == 1
    assert dict(stats.images) == {"train": 2, "val": 1}
    assert not (cfg.out_dir / "val/images/b_img0.jpg").exists()


def test_merge_requires_val_split(tmp_path: Path) -> None:
    a = _make_source(tmp_path / "raw" / "a", ["person"], {"train": [(1, ["0 0.5 0.5 0.1 0.1"])]})
    cfg = _cfg(
        tmp_path,
        [
            {
                "name": "a",
                "workspace": "w",
                "project": "a",
                "version": 1,
                "class_map": {"person": "person"},
            }
        ],
    )
    with pytest.raises(RuntimeError, match="val"):
        merge_sources(cfg, {"a": a})
