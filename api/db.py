"""Database tables (SQLAlchemy 2.0, async).

    alerts        one row per alert, updated in place by each lifecycle event (current state)
    alert_events  append-only log of every event received; event_id is unique, so a Kafka
                  redelivery is detected and ignored (idempotent consumer)
    incidents     critical alerts that people were told about, and who answered (notify/)

Track positions are not stored: they are high-volume and only matter live.
Schema changes go through Alembic (api/migrations); `create_all` is for tests / SQLite only.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JsonType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class AlertRow(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    camera_id: Mapped[str] = mapped_column(String(100))
    run_id: Mapped[str] = mapped_column(String(100))
    seq: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(20))  # rule | forecast
    kind: Mapped[str] = mapped_column(String(20))  # collision | zone
    severity: Mapped[str] = mapped_column(String(20))  # WARNING | CRITICAL (highest so far)
    status: Mapped[str] = mapped_column(String(10))  # open | closed
    track_ids: Mapped[list[int]] = mapped_column(JsonType)
    zone: Mapped[str | None] = mapped_column(String(100))
    start_t: Mapped[float] = mapped_column(Float)
    end_t: Mapped[float] = mapped_column(Float)
    min_ttc_s: Mapped[float | None] = mapped_column(Float)
    min_distance_m: Mapped[float | None] = mapped_column(Float)
    reasons: Mapped[list[str]] = mapped_column(JsonType)
    location_x_m: Mapped[float | None] = mapped_column(Float)
    location_y_m: Mapped[float | None] = mapped_column(Float)
    horizon_s: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[float | None] = mapped_column(Float)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    events: Mapped[list[AlertEventRow]] = relationship(
        back_populates="alert", order_by="AlertEventRow.id", lazy="raise"
    )

    __table_args__ = (
        Index("ix_alerts_opened_at", "opened_at"),
        Index("ix_alerts_camera_status", "camera_id", "status"),
        Index("ix_alerts_severity", "severity"),
    )


class AlertEventRow(Base):
    __tablename__ = "alert_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), unique=True)
    alert_id: Mapped[str] = mapped_column(ForeignKey("alerts.alert_id", ondelete="CASCADE"))
    event: Mapped[str] = mapped_column(String(20))  # opened | escalated | closed
    severity: Mapped[str] = mapped_column(String(20))
    t: Mapped[float] = mapped_column(Float)
    frame: Mapped[int] = mapped_column(Integer)
    emitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    alert: Mapped[AlertRow] = relationship(back_populates="events")

    __table_args__ = (Index("ix_alert_events_alert_id", "alert_id"),)


class IncidentRow(Base):
    """No foreign key to `alerts`: the notifier may see an alert before the API stored it."""

    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(400))  # same people, same run = one incident
    alert_id: Mapped[str] = mapped_column(String(200))
    camera_id: Mapped[str] = mapped_column(String(100))
    run_id: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(20))
    track_ids: Mapped[list[int]] = mapped_column(JsonType)
    zone: Mapped[str | None] = mapped_column(String(100))
    min_ttc_s: Mapped[float | None] = mapped_column(Float)
    location_x_m: Mapped[float | None] = mapped_column(Float)
    location_y_m: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    channel: Mapped[str] = mapped_column(String(20))  # telegram | log (= not sent)
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JsonType)  # to update them later
    supervisor_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    manager_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(String(300))  # last delivery problem
    acked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    acked_by: Mapped[str | None] = mapped_column(String(100))
    ack_shown: Mapped[bool] = mapped_column(Boolean)  # the messages show who answered

    __table_args__ = (
        Index("ix_incidents_created_at", "created_at"),
        Index("ix_incidents_key", "key"),
    )


def make_engine(url: str) -> AsyncEngine:
    return create_async_engine(url, pool_pre_ping=True)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker:
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_all(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
