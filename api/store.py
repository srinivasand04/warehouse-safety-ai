"""AlertStore: applies alert events to the database and answers the REST queries."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.orm import selectinload

from api.db import AlertEventRow, AlertRow
from api.events import AlertMessage

logger = logging.getLogger(__name__)

SEVERITY_RANK = {"WARNING": 1, "CRITICAL": 2}


def _min_opt(a: float | None, b: float | None) -> float | None:
    vals = [v for v in (a, b) if v is not None]
    return min(vals) if vals else None


@dataclass(frozen=True)
class AlertFilter:
    camera_id: str | None = None
    run_id: str | None = None
    severity: str | None = None
    status: str | None = None
    kind: str | None = None
    source: str | None = None
    since: datetime | None = None  # opened_at >= since

    def apply(self, stmt: Any) -> Any:  # any SQLAlchemy Select
        for col, val in (
            (AlertRow.camera_id, self.camera_id),
            (AlertRow.run_id, self.run_id),
            (AlertRow.severity, self.severity),
            (AlertRow.status, self.status),
            (AlertRow.kind, self.kind),
            (AlertRow.source, self.source),
        ):
            if val is not None:
                stmt = stmt.where(col == val)
        if self.since is not None:
            stmt = stmt.where(AlertRow.opened_at >= self.since)
        return stmt


class AlertStore:
    def __init__(self, sessionmaker: async_sessionmaker) -> None:
        self._sm = sessionmaker

    async def ping(self) -> bool:
        try:
            async with self._sm() as s:
                await s.execute(text("SELECT 1"))
            return True
        except Exception:  # health check: any failure = unhealthy
            logger.exception("Database ping failed")
            return False

    async def apply(self, msg: AlertMessage) -> AlertRow | None:
        """Upsert the alert and log the event. Returns None for a duplicate event_id."""
        try:
            async with self._sm() as s, s.begin():
                dup = await s.scalar(
                    select(AlertEventRow.id).where(AlertEventRow.event_id == str(msg.event_id))
                )
                if dup is not None:
                    logger.debug("Duplicate event %s ignored", msg.event_id)
                    return None
                row = await s.get(AlertRow, msg.alert_id)
                if row is None:
                    row = self._new_row(msg)
                    s.add(row)
                else:
                    self._update_row(row, msg)
                s.add(
                    AlertEventRow(
                        event_id=str(msg.event_id),
                        alert_id=msg.alert_id,
                        event=msg.event,
                        severity=msg.severity,
                        t=msg.t,
                        frame=msg.frame,
                        emitted_at=msg.emitted_at,
                        received_at=datetime.now(UTC),
                    )
                )
            return row
        except IntegrityError:  # another consumer stored the same event first
            logger.debug("Duplicate event %s (race) ignored", msg.event_id)
            return None

    @staticmethod
    def _new_row(msg: AlertMessage) -> AlertRow:
        loc = msg.location_m
        closed = msg.event == "closed"
        return AlertRow(
            alert_id=msg.alert_id,
            camera_id=msg.camera_id,
            run_id=msg.run_id,
            seq=msg.seq,
            source=msg.source,
            kind=msg.kind,
            severity=msg.severity,
            status="closed" if closed else "open",
            track_ids=list(msg.track_ids),
            zone=msg.zone,
            start_t=msg.start_t,
            end_t=msg.end_t,
            min_ttc_s=msg.min_ttc_s,
            min_distance_m=msg.min_distance_m,
            reasons=list(msg.reasons),
            location_x_m=loc[0] if loc else None,
            location_y_m=loc[1] if loc else None,
            horizon_s=msg.horizon_s,
            confidence=msg.confidence,
            opened_at=msg.emitted_at,
            updated_at=msg.emitted_at,
            closed_at=msg.emitted_at if closed else None,
        )

    @staticmethod
    def _update_row(row: AlertRow, msg: AlertMessage) -> None:
        if SEVERITY_RANK[msg.severity] > SEVERITY_RANK.get(row.severity, 0):
            row.severity = msg.severity  # never downgrade
        row.end_t = max(row.end_t, msg.end_t)
        row.min_ttc_s = _min_opt(row.min_ttc_s, msg.min_ttc_s)
        row.min_distance_m = _min_opt(row.min_distance_m, msg.min_distance_m)
        row.reasons = list(dict.fromkeys([*row.reasons, *msg.reasons]))  # ordered union
        if msg.location_m is not None:
            row.location_x_m, row.location_y_m = msg.location_m
        if msg.confidence is not None:
            row.confidence = msg.confidence
        row.updated_at = msg.emitted_at
        if msg.event == "closed":
            row.status = "closed"
            row.closed_at = msg.emitted_at

    async def list_alerts(
        self, flt: AlertFilter, limit: int = 50, offset: int = 0
    ) -> tuple[list[AlertRow], int]:
        async with self._sm() as s:
            total = await s.scalar(flt.apply(select(func.count()).select_from(AlertRow)))
            stmt = flt.apply(select(AlertRow)).order_by(
                AlertRow.opened_at.desc(), AlertRow.seq.desc()
            )
            rows = (await s.scalars(stmt.limit(limit).offset(offset))).all()
        return list(rows), int(total or 0)

    async def get_alert(self, alert_id: str) -> AlertRow | None:
        async with self._sm() as s:
            return await s.scalar(
                select(AlertRow)
                .where(AlertRow.alert_id == alert_id)
                .options(selectinload(AlertRow.events))
            )

    async def stats(self, flt: AlertFilter) -> dict[str, dict[str, int] | int]:
        """Counts: total, open, and per severity / kind / source / status."""
        out: dict[str, dict[str, int] | int] = {}
        async with self._sm() as s:
            for name, col in (
                ("by_severity", AlertRow.severity),
                ("by_kind", AlertRow.kind),
                ("by_source", AlertRow.source),
                ("by_status", AlertRow.status),
            ):
                stmt = flt.apply(select(col, func.count()).group_by(col))
                out[name] = {k: int(n) for k, n in (await s.execute(stmt)).all()}
        by_status = out["by_status"]
        assert isinstance(by_status, dict)
        out["total"] = sum(by_status.values())
        out["open"] = by_status.get("open", 0)
        return out
