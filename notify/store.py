"""Incidents in the database. The database is the to-do list of the notifier: a restart or a
network problem never loses a message, because unsent rows are simply picked up again."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker

from api.db import IncidentRow
from api.events import AlertMessage


def aware(t: datetime) -> datetime:
    """SQLite returns times without a zone; they are stored in UTC."""
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def incident_key(msg: AlertMessage) -> str:
    """Rule and forecast alerts about the same people in one run are one incident."""
    ids = "-".join(map(str, msg.track_ids))
    return f"{msg.camera_id}:{msg.run_id}:{msg.kind}:{msg.zone or ''}:{ids}"


class IncidentStore:
    def __init__(self, sessionmaker: async_sessionmaker) -> None:
        self._sm = sessionmaker

    async def add(
        self, msg: AlertMessage, channel: str, now: datetime, repeat_after_s: float
    ) -> IncidentRow | None:
        """None if this incident was already reported a short time ago."""
        key = incident_key(msg)
        async with self._sm() as s, s.begin():
            known = await s.scalar(
                select(IncidentRow.id)
                .where(IncidentRow.key == key)
                .where(IncidentRow.created_at > now - timedelta(seconds=repeat_after_s))
                .limit(1)
            )
            if known is not None:
                return None
            loc = msg.location_m or (None, None)
            row = IncidentRow(
                key=key,
                alert_id=msg.alert_id,
                camera_id=msg.camera_id,
                run_id=msg.run_id,
                kind=msg.kind,
                source=msg.source,
                track_ids=list(msg.track_ids),
                zone=msg.zone,
                min_ttc_s=msg.min_ttc_s,
                location_x_m=loc[0],
                location_y_m=loc[1],
                created_at=now,
                channel=channel,
                messages=[],
                ack_shown=False,
            )
            s.add(row)
        return row

    async def to_do(self, since: datetime) -> list[IncidentRow]:
        """Unsent, not passed on yet, or answered but not shown in the messages yet."""
        waiting = and_(IncidentRow.acked_at.is_(None), IncidentRow.manager_sent_at.is_(None))
        unshown = and_(IncidentRow.acked_at.is_not(None), IncidentRow.ack_shown.is_(False))
        async with self._sm() as s:
            stmt = select(IncidentRow).where(IncidentRow.created_at >= since)
            return list(await s.scalars(stmt.where(or_(waiting, unshown)).order_by(IncidentRow.id)))

    async def save(self, incident_id: int, **values: Any) -> None:
        """Only the given columns, so an answer that arrives meanwhile is never overwritten."""
        async with self._sm() as s, s.begin():
            await s.execute(
                update(IncidentRow).where(IncidentRow.id == incident_id).values(**values)
            )

    async def acknowledge(
        self, incident_id: int, by: str, now: datetime
    ) -> tuple[IncidentRow | None, bool]:
        """(incident, was this the first answer). The first person wins, also in a race."""
        async with self._sm() as s, s.begin():
            done = await s.execute(
                update(IncidentRow)
                .where(IncidentRow.id == incident_id, IncidentRow.acked_at.is_(None))
                .values(acked_at=now, acked_by=by)
            )
        async with self._sm() as s:
            return await s.get(IncidentRow, incident_id), done.rowcount == 1

    async def latest(self, camera_id: str | None = None, limit: int = 20) -> list[IncidentRow]:
        stmt = select(IncidentRow).order_by(IncidentRow.id.desc()).limit(limit)
        if camera_id is not None:
            stmt = stmt.where(IncidentRow.camera_id == camera_id)
        async with self._sm() as s:
            return list(await s.scalars(stmt))

    async def since(self, t: datetime) -> list[IncidentRow]:
        async with self._sm() as s:
            return list(await s.scalars(select(IncidentRow).where(IncidentRow.created_at >= t)))
