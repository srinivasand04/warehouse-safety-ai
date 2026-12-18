from __future__ import annotations

from pathlib import Path

import pytest

from core.config import PROJECT_ROOT, Settings, load_yaml


def test_settings_read_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cret")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    s = Settings(_env_file=None)
    assert s.postgres_port == 6543
    assert s.postgres_dsn.endswith("@localhost:6543/safefloor")
    assert "s3cret" not in repr(s)  # SecretStr keeps passwords out of logs


def test_relative_data_dir_resolves_to_project_root() -> None:
    s = Settings(_env_file=None, data_dir=Path("data"))
    assert s.data_path == PROJECT_ROOT / "data"


def test_load_yaml_data_config() -> None:
    cfg = load_yaml("configs/data.yaml")
    assert "synthetic" in cfg and cfg["synthetic"]["fps"] > 0


def test_load_yaml_rejects_non_mapping(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml(bad)
