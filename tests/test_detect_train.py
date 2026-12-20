from __future__ import annotations

from pathlib import Path

from core.config import PROJECT_ROOT, load_yaml
from vision.detect.evaluate import DetectionMetrics, resolve_device
from vision.detect.train import build_train_args, find_last_checkpoint


def test_build_train_args_applies_overrides() -> None:
    cfg = load_yaml("configs/detect_train.yaml")
    args = build_train_args(
        cfg, Path("/x/data.yaml"), {"epochs": 1, "imgsz": 320, "device": "cpu", "fraction": None}
    )
    assert args["epochs"] == 1 and args["imgsz"] == 320 and args["device"] == "cpu"
    assert "fraction" not in args  # None overrides are ignored
    assert args["data"] == str(Path("/x/data.yaml"))
    assert Path(args["project"]) == PROJECT_ROOT / "runs/detect"


def test_resolve_device_passthrough() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device(0) == 0


def test_metrics_target_check() -> None:
    m = DetectionMetrics(
        "test",
        map50=0.81,
        map50_95=0.5,
        precision=0.8,
        recall=0.7,
        ap50_per_class={"person": 0.8, "forklift": 0.82},
    )
    assert m.meets(0.80)
    assert not m.meets(0.85)


def test_build_train_args_keeps_absolute_project(tmp_path: Path) -> None:
    cfg = load_yaml("configs/detect_train.yaml")
    args = build_train_args(cfg, Path("d.yaml"), {"project": str(tmp_path), "device": "cpu"})
    assert args["project"] == str(tmp_path)


def test_find_last_checkpoint(tmp_path: Path) -> None:
    args = {"project": str(tmp_path), "name": "run"}
    assert find_last_checkpoint(args) is None
    last = tmp_path / "run" / "weights" / "last.pt"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"x")
    assert find_last_checkpoint(args) == last
