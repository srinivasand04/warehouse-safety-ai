"""Stream NVIDIA SmartSpaces ground truth and keep only floor positions (Step 4 data).

    python -m forecast.prepare            # every scene in configs/forecast.yaml
    python -m forecast.prepare --scenes Warehouse_001

Each ground_truth.json is 230-400 MB. It is read line by line over HTTP and never stored;
the result is one small .npz per scene in DATA_DIR/processed/forecast.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import requests

from core.config import get_settings, load_yaml
from core.logging import setup_logging
from forecast.data import CLASSES, Scene, parse_ground_truth

logger = logging.getLogger("forecast.prepare")

RETRIES = 3


def stream_lines(url: str) -> Iterator[str]:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        buf = b""
        for chunk in r.iter_content(chunk_size=1 << 20):
            *lines, buf = (buf + chunk).split(b"\n")
            for line in lines:
                yield line.decode("utf-8")
        if buf:
            yield buf.decode("utf-8")


def fetch_scene(url: str, class_map: dict[str, str], fps: float, dt_s: float) -> Scene:
    for attempt in range(1, RETRIES + 1):
        try:
            return parse_ground_truth(stream_lines(url), class_map, fps, dt_s)
        except requests.RequestException as exc:
            if attempt == RETRIES:
                raise
            logger.warning("Download failed (%s); retry %d/%d", exc, attempt, RETRIES - 1)
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def scene_path(data_root: Path, cfg: dict, scene: str) -> Path:
    return data_root / cfg["data"]["out_dir"] / f"{scene}.npz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract floor trajectories for forecasting")
    parser.add_argument("--config", default="configs/forecast.yaml")
    parser.add_argument("--scenes", nargs="*", help="default: every scene in the config")
    parser.add_argument("--force", action="store_true", help="rebuild existing files")
    args = parser.parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)
    cfg = load_yaml(args.config)
    data = cfg["data"]
    scenes = args.scenes or [s for names in data["splits"].values() for s in names]
    for scene in scenes:
        out = scene_path(settings.data_path, cfg, scene)
        if out.exists() and not args.force:
            logger.info("%s exists, skipped", out.name)
            continue
        url = (
            f"https://huggingface.co/datasets/{data['repo_id']}/resolve/main/"
            f"{data['root']}/{scene}/ground_truth.json"
        )
        t0 = time.monotonic()
        s = fetch_scene(url, data["class_map"], data["fps"], cfg["window"]["dt_s"])
        s.save(out)
        speed = np.linalg.norm(np.diff(s.xy, axis=0), axis=2) / s.dt_s
        moving = np.nanmean(np.where(np.isfinite(speed), speed > 0.3, np.nan), axis=0)
        counts = {
            c: f"{(s.cls == i).sum()} agents, {np.nanmean(moving[s.cls == i]):.0%} of time moving"
            for i, c in enumerate(CLASSES)
            if (s.cls == i).any()
        }
        logger.info("%s: %d steps, %s (%.0fs)", scene, len(s.xy), counts, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
