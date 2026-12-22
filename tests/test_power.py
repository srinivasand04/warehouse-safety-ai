from __future__ import annotations

import sys

from core.power import use_full_speed


def test_full_speed_is_only_asked_for_on_windows() -> None:
    assert use_full_speed() is (sys.platform == "win32")
