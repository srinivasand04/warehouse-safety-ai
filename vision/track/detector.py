"""Detector adapter: any Ultralytics model -> supervision Detections in OUR class ids.

The class map lets the same pipeline run with different weights:
  * our fine-tuned best.pt      {person: person, forklift: forklift}
  * a COCO model as a stand-in  {person: person, truck: forklift, car: forklift}
Classes not in the map are dropped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


class Detector(Protocol):
    """Anything that turns a BGR frame into Detections with target class ids."""

    class_names: list[str]

    def __call__(self, image: np.ndarray) -> sv.Detections: ...


class UltralyticsDetector:
    def __init__(
        self,
        weights: str | Path,
        class_map: dict[str, str],
        target_classes: list[str],
        *,
        conf: float = 0.3,
        imgsz: int = 640,
        device: str | int = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.class_names = list(target_classes)
        self.conf, self.imgsz, self.device = conf, imgsz, device

        model_names: dict[int, str] = {int(k): str(v).lower() for k, v in self.model.names.items()}
        target_idx = {n: i for i, n in enumerate(self.class_names)}
        cmap = {k.lower(): v.lower() for k, v in class_map.items()}
        unknown = set(cmap) - set(model_names.values())
        if unknown:
            raise ValueError(f"class_map keys {sorted(unknown)} are not classes of {weights}")
        # model class id -> target class id (absent = drop)
        self._lut = {mid: target_idx[cmap[n]] for mid, n in model_names.items() if n in cmap}
        logger.info(
            "Detector %s: %s",
            weights,
            {model_names[k]: self.class_names[v] for k, v in self._lut.items()},
        )

    def __call__(self, image: np.ndarray) -> sv.Detections:
        result = self.model.predict(
            image, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        dets = sv.Detections.from_ultralytics(result)
        return remap_classes(dets, self._lut)


def remap_classes(dets: sv.Detections, lut: dict[int, int]) -> sv.Detections:
    """Keep detections whose class is in `lut` and rewrite class_id to target ids."""
    if len(dets) == 0:
        return dets
    keep = np.array([int(c) in lut for c in dets.class_id], dtype=bool)
    dets = dets[keep]
    if len(dets):
        dets.class_id = np.array([lut[int(c)] for c in dets.class_id], dtype=int)
    return dets
