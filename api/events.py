"""Wire format for everything that flows through Kafka / the WebSocket (Step 5).

Two event types share one envelope:
    TrackFrame    all object positions of one camera frame (drives the live floor map)
    AlertMessage  one alert lifecycle change: opened / escalated / closed

Alerts carry `source`: "rule" (Step 3 risk engine) or "forecast" (Step 4 GAT+GRU predicts a
collision up to `horizon_s` seconds ahead). Consumers handle both with the same code.
`schema_version` lets producers and consumers evolve independently.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

SCHEMA_VERSION = 1

AlertKind = Literal["collision", "zone"]
AlertSource = Literal["rule", "forecast"]
LifecycleEvent = Literal["opened", "escalated", "closed"]
SeverityName = Literal["WARNING", "CRITICAL"]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _finite(v: float | None) -> float | None:
    """NaN/inf -> None (JSON has no NaN; stationary objects have no heading)."""
    return None if v is None or not math.isfinite(v) else v


class _Event(BaseModel):
    """Common envelope fields."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = SCHEMA_VERSION
    event_id: UUID = Field(default_factory=uuid4)
    camera_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1, description="One pipeline run / replay session")
    emitted_at: datetime = Field(default_factory=_utcnow, description="Wall clock, UTC")
    t: float = Field(ge=0, description="Video time, seconds")
    frame: int = Field(ge=0)


class TrackPoint(BaseModel):
    """One object on the floor plan."""

    model_config = ConfigDict(frozen=True)

    track_id: int
    cls: str
    x_m: float
    y_m: float
    vx: float | None = None
    vy: float | None = None
    speed: float | None = None
    heading_deg: float | None = None
    operator: bool = Field(False, description="Forklift driver (ignored by the risk engine)")
    future: list[tuple[float, float]] | None = Field(
        None, description="Forecast floor path, 0.2 s per point (Step 4); None = no forecast"
    )

    box: tuple[float, float, float, float] | None = Field(
        None, description="Detection box x1, y1, x2, y2 in camera pixels"
    )

    @field_validator("vx", "vy", "speed", "heading_deg", mode="before")
    @classmethod
    def _clean(cls, v: float | None) -> float | None:
        return _finite(v)


class TrackFrame(_Event):
    type: Literal["tracks"] = "tracks"
    objects: list[TrackPoint]


class AlertMessage(_Event):
    type: Literal["alert"] = "alert"
    event: LifecycleEvent
    alert_id: str = Field(description="Globally unique: <camera_id>:<run_id>:<seq>")
    seq: int = Field(ge=1, description="Alert number within the run")
    source: AlertSource = "rule"
    kind: AlertKind
    severity: SeverityName
    track_ids: list[int] = Field(min_length=1)
    zone: str | None = None
    start_t: float
    end_t: float = Field(description="Last time the hazard was seen (so far)")
    min_ttc_s: float | None = None
    min_distance_m: float | None = None
    reasons: list[str] = Field(default_factory=list)
    location_m: tuple[float, float] | None = Field(
        None, description="Floor position of the person at risk, for the map"
    )
    horizon_s: float | None = Field(None, gt=0, description="forecast only: seconds ahead")
    confidence: float | None = Field(None, ge=0, le=1, description="forecast only")

    @model_validator(mode="after")
    def _check(self) -> AlertMessage:
        if self.end_t < self.start_t:
            raise ValueError("end_t must be >= start_t")
        if self.source == "forecast" and self.horizon_s is None:
            raise ValueError("forecast alerts need horizon_s")
        if self.source == "rule" and (self.horizon_s is not None or self.confidence is not None):
            raise ValueError("horizon_s/confidence are for forecast alerts only")
        return self

    @staticmethod
    def make_id(camera_id: str, run_id: str, seq: int, source: AlertSource = "rule") -> str:
        """Rule and forecast alerts are numbered separately, so forecast ids get an 'f'."""
        return f"{camera_id}:{run_id}:{'f' if source == 'forecast' else ''}{seq}"


Event = Annotated[TrackFrame | AlertMessage, Field(discriminator="type")]
_EVENT_ADAPTER: TypeAdapter[TrackFrame | AlertMessage] = TypeAdapter(Event)


def parse_event(data: bytes | str) -> TrackFrame | AlertMessage:
    """JSON from Kafka / a socket -> the right model (picked by `type`)."""
    return _EVENT_ADAPTER.validate_json(data)


def dump_event(event: TrackFrame | AlertMessage) -> bytes:
    return event.model_dump_json().encode("utf-8")
