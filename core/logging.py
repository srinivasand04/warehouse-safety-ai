"""One-line logging setup shared by CLIs and services."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: str | int = "INFO") -> None:
    """Configure the root logger once; safe to call repeatedly."""
    logging.basicConfig(level=level, format=_FORMAT, force=True)
