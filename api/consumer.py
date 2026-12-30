"""Background task: bus -> database (alerts) + WebSocket hub (alerts and positions)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable
from datetime import UTC, datetime

from api.bus import AnyEvent, EventSource
from api.db import AlertRow
from api.events import AlertMessage, TrackFrame
from api.hub import LiveHub
from api.schemas import AlertOut, AlertUpdateMessage
from api.store import AlertFilter, AlertStore

logger = logging.getLogger(__name__)


def closing_message(row: AlertRow) -> AlertMessage:
    """The "closed" event that the producer of this alert never sent."""
    located = row.location_x_m is not None and row.location_y_m is not None
    return AlertMessage(
        camera_id=row.camera_id,
        run_id=row.run_id,
        t=row.end_t,
        frame=0,
        event="closed",
        alert_id=row.alert_id,
        seq=row.seq,
        source=row.source,
        kind=row.kind,
        severity=row.severity,
        track_ids=row.track_ids,
        zone=row.zone,
        start_t=row.start_t,
        end_t=row.end_t,
        min_ttc_s=row.min_ttc_s,
        min_distance_m=row.min_distance_m,
        reasons=row.reasons,
        location_m=(row.location_x_m, row.location_y_m) if located else None,
        horizon_s=row.horizon_s,
        confidence=row.confidence,
    )


class EventProcessor:
    def __init__(
        self,
        store: AlertStore,
        hub: LiveHub,
        max_track_age_s: float = 5.0,
        commit_interval_s: float = 1.0,
        db_retries: int = 3,
    ) -> None:
        self.store = store
        self.hub = hub
        self.max_track_age_s = max_track_age_s
        self.commit_interval_s = commit_interval_s
        self.db_retries = db_retries
        self.state = "starting"
        self.processed = 0
        self.failed = 0
        self.started_at = datetime.now(UTC)

    async def handle(self, ev: AnyEvent) -> None:
        if isinstance(ev, TrackFrame):
            age = (datetime.now(UTC) - ev.emitted_at).total_seconds()
            if age > self.max_track_age_s:  # catching up after downtime: old positions are noise
                return
            self.hub.remember(ev)
            self.hub.broadcast(ev.camera_id, ev.model_dump_json())
        else:
            row = await self._store_with_retry(ev)
            if row is None:
                return  # duplicate delivery: already stored and broadcast
            msg = AlertUpdateMessage(event=ev, alert=AlertOut.from_row(row))
            self.hub.broadcast(ev.camera_id, msg.model_dump_json())
        self.processed += 1

    async def close_abandoned(self, cameras: Iterable[str], silent_s: float = 10.0) -> int:
        """Close the open alerts of live cameras that stopped sending.

        A killed camera program cannot close them itself, and the siren would never stop.
        """
        now = datetime.now(UTC)
        n = 0
        for cam in cameras:
            last = self.hub.latest_frames.get(cam)
            seen = max(self.started_at, last.emitted_at) if last else self.started_at
            if (now - seen).total_seconds() < silent_s:
                continue
            rows, _ = await self.store.list_alerts(AlertFilter(camera_id=cam, status="open"), 500)
            for row in rows:
                logger.warning("Closing %s: the camera stopped sending", row.alert_id)
                await self.handle(closing_message(row))
                n += 1
        return n

    async def _store_with_retry(self, ev: AlertMessage) -> AlertRow | None:
        delay = 0.5
        for attempt in range(1, self.db_retries + 1):
            try:
                return await self.store.apply(ev)
            except Exception:
                if attempt == self.db_retries:
                    raise
                logger.warning("DB write failed (attempt %d), retrying in %.1fs", attempt, delay)
                await asyncio.sleep(delay)
                delay *= 2
        return None

    async def run(self, source: EventSource) -> None:
        """Process events until cancelled. Offsets are committed after alerts are stored."""
        last_commit = time.monotonic()
        self.state = "running"
        async for ev in source.events():
            try:
                await self.handle(ev)
            except Exception:
                self.failed += 1
                logger.exception("Failed to process %s event %s", ev.type, ev.event_id)
            now = time.monotonic()
            if isinstance(ev, AlertMessage) or now - last_commit >= self.commit_interval_s:
                await source.commit()
                last_commit = now

    async def run_forever(self, source: EventSource, retry_s: float = 5.0) -> None:
        """Keep consuming; reconnect if the broker is down or drops us. The REST API stays up."""
        try:
            while True:
                try:
                    await source.start()
                    await self.run(source)
                    return  # source ended (in-memory bus closed)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.state = "reconnecting"
                    logger.warning("Event source failed (%s); retrying in %.0fs", exc, retry_s)
                    await source.stop()
                    await asyncio.sleep(retry_s)
        finally:
            self.state = "stopped"
            await source.stop()
