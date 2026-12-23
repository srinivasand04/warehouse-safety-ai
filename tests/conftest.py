from __future__ import annotations

from pathlib import Path

import pytest

from core.power import use_full_speed
from vision.io.synthetic import make_synthetic_video


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 30-frame, 10 fps synthetic clip shared by all tests in the session."""
    path = tmp_path_factory.mktemp("videos") / "synthetic.mp4"
    return make_synthetic_video(path, num_frames=30, fps=10.0, width=320, height=240)


def pytest_configure() -> None:
    use_full_speed()  # Windows slows background programs on battery
