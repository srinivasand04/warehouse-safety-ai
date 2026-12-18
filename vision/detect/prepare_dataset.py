"""CLI: download the Roboflow sources and build data/processed/detect/.

python -m vision.detect.prepare_dataset
python -m vision.detect.prepare_dataset --skip-download   # re-merge existing downloads
"""

from __future__ import annotations

import argparse
import logging
import sys

from core.config import get_settings, load_yaml
from core.logging import setup_logging
from vision.detect.dataset import DatasetConfig, download_source, merge_sources

logger = logging.getLogger("prepare_dataset")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and merge detection datasets.")
    parser.add_argument("--config", default="configs/detect_data.yaml")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    cfg = DatasetConfig.from_dict(load_yaml(args.config), settings.data_path)

    api_key = settings.roboflow_api_key.get_secret_value()
    source_dirs = {}
    for spec in cfg.sources:
        if args.skip_download:
            source_dirs[spec.name] = cfg.raw_dir / spec.name
        else:
            source_dirs[spec.name] = download_source(spec, cfg.raw_dir, api_key, cfg.export_format)

    stats = merge_sources(cfg, source_dirs)
    logger.info("Merged dataset written to %s", cfg.out_dir)
    for split in ("train", "val", "test"):
        logger.info(
            "  %-5s %6d images | dup dropped %5d | instances %s",
            split,
            stats.images[split],
            stats.duplicates[split],
            dict(stats.instances[split]),
        )
    logger.info("  images per source: %s", dict(stats.per_source))
    return 0


if __name__ == "__main__":
    sys.exit(main())
