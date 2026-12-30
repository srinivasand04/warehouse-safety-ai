"""REST and WebSocket response models (what the dashboard receives)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from api.db import AlertEventRow, AlertRow, IncidentRow
from api.events import AlertMessage, TrackFrame
from notify.store import aware


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    alert_id: str
    camera_id: str
    run_id: str
    seq: int
    source: str
    kind: str
    severity: str
    status: Literal["open", "closed"]
    track_ids: list[int]
    zone: str | None
    start_t: float
    end_t: float
    duration_s: float
    min_ttc_s: float | None
    min_distance_m: float | None
    reasons: list[str]
    location_m: tuple[float, float] | None
    horizon_s: float | None
    confidence: float | None
    opened_at: datetime
    updated_at: datetime
    closed_at: datetime | None

    @classmethod
    def from_row(cls, row: AlertRow) -> AlertOut:
        loc = (
            (row.location_x_m, row.location_y_m)
            if row.location_x_m is not None and row.location_y_m is not None
            else None
        )
        data = {c: getattr(row, c) for c in cls.model_fields if hasattr(row, c)}
        return cls(**data, duration_s=round(row.end_t - row.start_t, 3), location_m=loc)


class AlertEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    event_id: str
    event: str
    severity: str
    t: float
    frame: int
    emitted_at: datetime
    received_at: datetime

    @classmethod
    def from_row(cls, row: AlertEventRow) -> AlertEventOut:
        return cls.model_validate(row)


class AlertDetail(AlertOut):
    events: list[AlertEventOut]


class AlertPage(BaseModel):
    items: list[AlertOut]
    total: int
    limit: int
    offset: int


class Stats(BaseModel):
    total: int
    open: int
    by_severity: dict[str, int]
    by_kind: dict[str, int]
    by_source: dict[str, int]
    by_status: dict[str, int]


class IncidentOut(BaseModel):
    """Who was told about a critical alert. Chat ids and message texts stay inside."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    alert_id: str
    camera_id: str
    run_id: str
    kind: str
    track_ids: list[int]
    zone: str | None
    created_at: datetime
    channel: str
    supervisor_sent_at: datetime | None
    manager_sent_at: datetime | None
    error: str | None
    acked_at: datetime | None
    acked_by: str | None
    escalate_at: datetime

    @classmethod
    def from_row(cls, row: IncidentRow, escalate_after_s: float) -> IncidentOut:
        data = {c: getattr(row, c) for c in cls.model_fields if hasattr(row, c)}
        for c in ("created_at", "supervisor_sent_at", "manager_sent_at", "acked_at"):
            data[c] = aware(data[c]) if data[c] else None
        return cls(**data, escalate_at=data["created_at"] + timedelta(seconds=escalate_after_s))


class LoginIn(BaseModel):
    password: str = Field(max_length=200)


class SessionOut(BaseModel):
    login_required: bool
    logged_in: bool


class Acknowledge(BaseModel):
    by: str = Field("Dashboard", min_length=1, max_length=100)


class DemoRun(BaseModel):
    camera_id: str
    run_id: str
    duration_s: float


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    bus: Literal["kafka", "memory"]
    consumer: str = Field(description="starting | running | reconnecting | stopped")
    events_processed: int
    ws_clients: int


# --- WebSocket messages (server -> client) ---


class SnapshotMessage(BaseModel):
    """First message after connecting: current positions and open alerts."""

    type: Literal["snapshot"] = "snapshot"
    frames: list[TrackFrame]
    open_alerts: list[AlertOut]


class AlertUpdateMessage(BaseModel):
    """An alert changed: `event` is what happened, `alert` the stored state to upsert."""

    type: Literal["alert_update"] = "alert_update"
    event: AlertMessage
    alert: AlertOut
