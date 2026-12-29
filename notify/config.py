"""Settings of the notifier (configs/notify.yaml)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class NotifyConfig:
    consumer_group: str = "safefloor-notifier"
    escalate_after_s: float = 120.0
    repeat_after_s: float = 300.0
    max_alert_age_s: float = 30.0
    give_up_after_s: float = 600.0
    picture: bool = True
    summary_at: str = ""
    timezone: str = "UTC"

    def __post_init__(self) -> None:
        if not 0 < self.escalate_after_s < self.give_up_after_s:
            raise ValueError("escalate_after_s must be above 0 and below give_up_after_s")
        ZoneInfo(self.timezone)  # a typo must fail at the start, not at 18:00
        if self.summary_at:
            time.fromisoformat(self.summary_at)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NotifyConfig:
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown notify settings: {sorted(unknown)}")
        return cls(**d)

    def next_summary(self, now: datetime) -> datetime | None:
        """The first summary time after `now`, or None when it is off."""
        if not self.summary_at:
            return None
        local = now.astimezone(ZoneInfo(self.timezone))
        at = datetime.combine(local.date(), time.fromisoformat(self.summary_at), local.tzinfo)
        return at if at > local else at + timedelta(days=1)
