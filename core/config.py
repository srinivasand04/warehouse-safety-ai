"""Application settings.

Secrets and environment-specific values come from environment variables / `.env`
(via pydantic-settings). Experiment/pipeline knobs live in YAML under `configs/`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Typed view over environment variables (case-insensitive)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    data_dir: Path = Path("data")

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "safefloor"
    postgres_user: str = "safefloor"
    postgres_password: SecretStr = SecretStr("")

    database_url: SecretStr | None = None  # override, e.g. sqlite+aiosqlite:///api.db

    kafka_bootstrap_servers: str = "localhost:9092"
    event_bus: Literal["kafka", "memory"] = "kafka"  # memory = API runs without Kafka
    redis_url: str = "redis://localhost:6379/0"

    roboflow_api_key: SecretStr = SecretStr("")

    # Alert messages (notify/). Empty = messages are only logged.
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_supervisor_chat_id: str = ""
    telegram_manager_chat_id: str = ""  # empty = the supervisor's chat
    telegram_api_url: str = "https://api.telegram.org"

    dashboard_password: SecretStr = SecretStr("")  # empty = no login
    camera_url: SecretStr = SecretStr("")  # may hold the camera's own password: never log it
    api_url: str = "http://localhost:8000"  # where vision.live sends the pictures

    @property
    def data_path(self) -> Path:
        """Absolute data directory (relative paths resolve against the project root)."""
        return self.data_dir if self.data_dir.is_absolute() else PROJECT_ROOT / self.data_dir

    @property
    def postgres_dsn(self) -> str:
        pwd = self.postgres_password.get_secret_value()
        return (
            f"postgresql://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def async_database_url(self) -> str:
        """SQLAlchemy async URL: DATABASE_URL if set, else Postgres via asyncpg."""
        if self.database_url is not None:
            return self.database_url.get_secret_value()
        return self.postgres_dsn.replace("postgresql://", "postgresql+asyncpg://", 1)


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so .env is parsed once per process."""
    return Settings()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config; relative paths resolve against the project root."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {p} must be a mapping, got {type(data).__name__}")
    return data
