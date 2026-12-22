"""Background task: bus -> database (alerts) + WebSocket hub (alerts and positions)."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime

from api.bus import AnyEvent, EventSource
from api.db import AlertRow
from api.events import AlertMessage, TrackFrame
from api.hub import LiveHub
from api.schemas import AlertOut, AlertUpdateMessage
from api.store import AlertStore

logger = logging.getLogger(__name__)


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
