"""Download sample videos listed in configs/data.yaml, and/or generate a synthetic one.

Examples:
    python scripts/download_sample_video.py --synthetic
    python scripts/download_sample_video.py --url https://example.com/clip.mp4 --name clip.mp4
    python scripts/download_sample_video.py            # everything in configs/data.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import requests
from tqdm import tqdm

from core.config import get_settings, load_yaml
from core.logging import setup_logging
from vision.io.synthetic import make_synthetic_video

logger = logging.getLogger("download_sample_video")

CHUNK = 1 << 20  # 1 MiB
TIMEOUT_S = 30


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha256: str = "", *, force: bool = False) -> Path:
    """Stream `url` to `dest` atomically (via .part file); skip if it already exists."""
    if dest.exists() and not force:
        logger.info("Already present, skipping: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    headers = {"User-Agent": "safefloor-ai-downloader/0.1"}
    with requests.get(url, stream=True, timeout=TIMEOUT_S, headers=headers) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with (
            tmp.open("wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                bar.update(len(chunk))

    if expected_sha256:
        actual = sha256_of(tmp)
        if actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise ValueError(f"sha256 mismatch for {dest.name}: {actual} != {expected_sha256}")
    tmp.replace(dest)
    logger.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--url", help="Download a single URL instead of the config list")
    parser.add_argument("--name", default="sample.mp4", help="Filename for --url")
    parser.add_argument(
        "--synthetic", action="store_true", help="Only generate the synthetic video"
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    cfg = load_yaml(args.config)
    videos_dir = settings.data_path / cfg.get("videos_dir", "raw/videos")

    try:
        if args.url:
            download(args.url, videos_dir / args.name, force=args.force)
            return 0

        syn = cfg.get("synthetic", {})
        syn_path = videos_dir / syn.get("name", "synthetic_crossing.mp4")
        if args.force or not syn_path.exists():
            make_synthetic_video(
                syn_path,
                num_frames=int(syn.get("num_frames", 150)),
                fps=float(syn.get("fps", 30)),
                width=int(syn.get("width", 1280)),
                height=int(syn.get("height", 720)),
            )
        if args.synthetic:
            return 0

        for sample in cfg.get("samples", []):
            if not sample.get("url"):
                logger.warning("No URL set for %s in %s, skipping", sample.get("name"), args.config)
                continue
            download(
                sample["url"],
                videos_dir / sample["name"],
                sample.get("sha256", ""),
                force=args.force,
            )
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        logger.error("Failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
