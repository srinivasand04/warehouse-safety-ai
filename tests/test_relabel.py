"""Tests for pseudo-labelling missing people (fake teacher, no model download)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from vision.detect.relabel import (
    RelabelConfig,
    decide,
    iou_matrix,
    mask_regions,
    relabel,
    source_of,
    xyxy_to_yolo_line,
    yolo_to_xyxy,
)

W, H = 200, 100


def _cfg(tmp_path: Path, **kw) -> RelabelConfig:
    base = {"src_dir": tmp_path / "src", "out_dir": tmp_path / "out", "samples": 4}
    return RelabelConfig(**{**base, **kw})


def _box(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    return [x1, y1, x2, y2]


# ---------------------------------------------------------------- geometry


def test_yolo_round_trip() -> None:
    line = xyxy_to_yolo_line(0, _box(20, 10, 60, 90), W, H)
    cls, boxes = yolo_to_xyxy([line, "", "1 0.5 0.5 0.1 0.1 0.2"], W, H)  # bad line skipped
    assert cls.tolist() == [0]
    np.testing.assert_allclose(boxes[0], [20, 10, 60, 90], atol=1e-3)


def test_yolo_line_clips_to_image() -> None:
    line = xyxy_to_yolo_line(1, _box(-10, -5, 50, 120), W, H)
    _, boxes = yolo_to_xyxy([line], W, H)
    np.testing.assert_allclose(boxes[0], [0, 0, 50, 100], atol=1e-3)


def test_iou_matrix() -> None:
    a = np.array([_box(0, 0, 10, 10)])
    b = np.array([_box(0, 0, 10, 10), _box(5, 0, 15, 10), _box(20, 20, 30, 30)])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)
    assert iou_matrix(a, np.empty((0, 4))).shape == (1, 0)


# ---------------------------------------------------------------- decide


def test_decide_splits_matched_added_doubtful_ignored(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    gt = np.array([_box(0, 0, 20, 40)])
    teacher = np.array(
        [
            _box(1, 1, 21, 41),  # matches the GT person
            _box(50, 0, 70, 40),  # confident, unlabelled -> add
            _box(100, 0, 120, 40),  # unsure, unlabelled -> doubtful
            _box(150, 0, 170, 40),  # below conf_doubt -> ignored
            _box(180, 0, 184, 40),  # 4 px wide -> ignored as too small
        ]
    )
    conf = np.array([0.9, 0.8, 0.3, 0.1, 0.9])
    d = decide(gt, teacher, conf, cfg)
    assert d.matched == 1
    np.testing.assert_allclose(d.add, [_box(50, 0, 70, 40)])
    np.testing.assert_allclose(d.doubtful, [_box(100, 0, 120, 40)])


def test_decide_with_no_teacher_boxes(tmp_path: Path) -> None:
    d = decide(np.array([_box(0, 0, 20, 40)]), np.empty((0, 4)), np.empty(0), _cfg(tmp_path))
    assert d.matched == 0 and len(d.add) == 0 and len(d.doubtful) == 0


def test_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="conf_doubt"):
        _cfg(tmp_path, conf_add=0.3, conf_doubt=0.5)
    with pytest.raises(ValueError, match="splits"):
        _cfg(tmp_path, splits=("training",))
    with pytest.raises(ValueError, match="Unknown relabel config keys"):
        RelabelConfig.from_dict({"conf_ad": 0.5}, tmp_path)


def test_source_of() -> None:
    assert source_of("fk6k_img_001.jpg") == "fk6k"


# ---------------------------------------------------------------- end to end


class FakeTeacher:
    def __init__(self, boxes: dict[str, list[tuple[list[float], float]]]) -> None:
        self.boxes = boxes
        self.seen: list[str] = []

    def __call__(self, paths: Sequence[Path]) -> Iterator[tuple[Path, np.ndarray, np.ndarray]]:
        for p in paths:
            self.seen.append(p.name)
            items = self.boxes.get(p.name, [])
            b = np.array([x for x, _ in items], dtype=float).reshape(-1, 4)
            yield p, b, np.array([c for _, c in items], dtype=float)


def _make_dataset(root: Path) -> None:
    """Merged-style dataset: <split>/images/<source>_<name>.jpg + YOLO labels."""
    root.mkdir(parents=True)
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "names": {0: "person", 1: "forklift"},
            }
        )
    )
    (root / "SOURCES.md").write_text("# Dataset sources\n")
    person = xyxy_to_yolo_line(0, _box(0, 0, 20, 40), W, H)
    forklift = xyxy_to_yolo_line(1, _box(100, 20, 180, 90), W, H)
    files = {
        "train": {"a_full.jpg": [person, forklift], "a_empty.jpg": [], "b_doubt.jpg": [forklift]},
        "val": {"b_v.jpg": [person]},
        "test": {"a_t.jpg": []},
    }
    for split, items in files.items():
        for name, lines in items.items():
            (root / split / "images").mkdir(parents=True, exist_ok=True)
            (root / split / "labels").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / split / "images" / name), np.zeros((H, W, 3), np.uint8))
            (root / split / "labels" / name.replace(".jpg", ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )


TEACHER = {
    "a_full.jpg": [(_box(1, 1, 21, 41), 0.9)],  # already labelled
    "a_empty.jpg": [(_box(40, 10, 60, 90), 0.85), (_box(70, 10, 90, 90), 0.7)],  # 2 missing
    "b_doubt.jpg": [(_box(10, 10, 30, 90), 0.3)],  # doubtful -> masked (or dropped)
    "a_t.jpg": [(_box(10, 10, 30, 90), 0.95)],
}


def test_relabel_writes_fixed_dataset_and_report(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "src")
    cfg = _cfg(tmp_path, splits=("train", "val"), doubtful="drop")
    teacher = FakeTeacher(TEACHER)
    report = relabel(cfg, teacher)

    out = tmp_path / "out"
    added = (out / "train/labels/a_empty.txt").read_text().splitlines()
    assert len(added) == 2 and all(ln.startswith("0 ") for ln in added)
    assert len((out / "train/labels/a_full.txt").read_text().splitlines()) == 2  # unchanged
    assert not (out / "train/images/b_doubt.jpg").exists()  # dropped
    assert (out / "test/labels/a_t.txt").read_text() == ""  # test not relabelled, copied
    assert "a_t.jpg" not in teacher.seen

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert Path(data["path"]) == out.resolve() and data["test"] == "test/images"
    assert (out / "SOURCES.md").exists()

    totals = report.totals()
    assert totals["a"].added_persons == 2 and totals["a"].teacher_matched == 1
    assert totals["a"].missing_rate == pytest.approx(2 / 3)
    assert totals["b"].images_dropped == 1 and totals["b"].doubtful_persons == 1
    saved = json.loads((out / "relabel_report.json").read_text())
    assert saved["per_source"]["a"]["empty_images"] == 2  # a_empty + a_t
    assert len(list((out / "review").iterdir())) == 2  # a_empty, b_doubt
    assert (tmp_path / "src/train/labels/a_empty.txt").read_text() == ""  # source untouched


def test_audit_only_writes_report_but_no_dataset(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "src")
    relabel(_cfg(tmp_path), FakeTeacher(TEACHER), audit_only=True)
    assert not (tmp_path / "out").exists()
    saved = json.loads((tmp_path / "out_audit/relabel_report.json").read_text())
    assert saved["per_source"]["a"]["added_persons"] == 3  # train 2 + test 1


def test_keep_doubtful_images_when_policy_is_keep(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "src")
    relabel(_cfg(tmp_path, doubtful="keep"), FakeTeacher(TEACHER))
    img = cv2.imread(str(tmp_path / "out/train/images/b_doubt.jpg"))
    assert img is not None and img.max() == 0  # copied unchanged


def test_mask_policy_greys_out_doubtful_person(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "src")
    # Make the source image non-uniform so the mean fill is visible.
    src_img = tmp_path / "src/train/images/b_doubt.jpg"
    img = np.zeros((H, W, 3), np.uint8)
    img[:, W // 2 :] = 200
    cv2.imwrite(str(src_img), img)
    report = relabel(_cfg(tmp_path), FakeTeacher(TEACHER))  # default policy: mask
    out = cv2.imread(str(tmp_path / "out/train/images/b_doubt.jpg"))
    assert abs(int(out[50, 20].mean()) - 100) <= 3  # doubtful box filled with the mean
    assert int(out[50, 60].mean()) <= 3  # outside the box: unchanged
    assert report.totals()["b"].images_masked == 1


def test_mask_regions_never_touches_labelled_boxes() -> None:
    img = np.full((10, 10, 3), 50, np.uint8)
    img[0, 0] = 250
    out = mask_regions(img, np.array([_box(0, 0, 10, 10)]), np.array([_box(0, 0, 5, 10)]))
    assert out[0, 0].tolist() == [250, 250, 250]  # protected half unchanged
    assert (out[:, 5:] != 50).all()  # masked half got the mean (52)


def test_relabel_refuses_same_output_dir(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "src")
    with pytest.raises(ValueError, match="out_dir"):
        relabel(_cfg(tmp_path, out_dir=tmp_path / "src"), FakeTeacher({}))


def test_yolo_teacher_batches_and_halves_on_out_of_memory() -> None:
    torch = pytest.importorskip("torch")
    from vision.detect.relabel import YoloTeacher

    class Boxes:
        xyxy = torch.zeros((1, 4))
        conf = torch.ones(1)

    class Res:
        boxes = Boxes()

    class FakeModel:
        """Like Ultralytics: a list is one batch, whatever kw["batch"] says."""

        def __init__(self) -> None:
            self.sizes: list[int] = []

        def predict(self, paths, stream, **kw):
            self.sizes.append(len(paths))
            if len(paths) > 2:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return (Res() for _ in paths)

    teacher = YoloTeacher.__new__(YoloTeacher)
    teacher.model = FakeModel()
    teacher.kw = {"batch": 4}
    paths = [Path(f"{i}.jpg") for i in range(7)]
    out = list(teacher(paths))
    assert [p for p, _, _ in out] == paths  # every image once, in order
    assert teacher.model.sizes[0] == 4  # never more than `batch` images per call
    assert max(teacher.model.sizes[1:]) <= 2  # after the OOM, batch 2 for the rest
    assert teacher.kw["batch"] == 2
