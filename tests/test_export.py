from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from core.tracking import log_run
from vision.detect.export import agreement, exported_path


def _box(x: float) -> np.ndarray:
    return np.array([x, 0, x + 10, 10], dtype=float)


def test_exported_path_keeps_sizes_apart() -> None:
    w = Path("weights/best.pt")
    assert exported_path(w, 480) == Path("weights/best_480.onnx")
    assert exported_path(w, 640) == Path("weights/best_640.onnx")


def test_agreement_needs_class_overlap_and_unique_match() -> None:
    ref = [(0, _box(0)), (0, _box(100)), (1, _box(200))]
    assert agreement(ref, ref) == 3
    assert agreement(ref, [(0, _box(1)), (0, _box(150)), (0, _box(200))]) == 1
    assert agreement([(0, _box(0)), (0, _box(1))], [(0, _box(0))]) == 1


def test_tracking_is_optional(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)  # import mlflow -> ImportError
    assert log_run("x", {"a": 1}, {"m": 0.5}) is None
