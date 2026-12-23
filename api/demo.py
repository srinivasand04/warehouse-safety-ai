"""Recorded runs that the dashboard can play with one click.

The API image has no AI model (no torch), so it cannot compute forecasts. Each run is therefore
recorded once, with the real rules and forecast (`python scripts/make_scenario.py --record`),
as one JSON event per line. Playing it sends the events to the bus at real-time speed, so they
take the normal way: Kafka -> API -> database and WebSocket.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from uuid import uuid4

from api.bus import AnyEvent, EventBus
from api.events import AlertMessage, dump_event, parse_event
from api.replay import replay

logger = logging.getLogger(__name__)

Batch = tuple[float, list[AnyEvent]]


def save_recording(batches: Iterable[Batch], path: Path) -> int:
    """Write the events of a run, one JSON document per line. Returns the number of events."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")  # a stopped recording never replaces a good one
    n = 0
    with part.open("wb") as f:
        for _, events in batches:
            for ev in events:
                f.write(dump_event(ev) + b"\n")
                n += 1
    part.replace(path)
    return n


def load_recording(path: Path, run_id: str) -> list[Batch]:
    """Read a recording as a new run: fresh ids, or the store would skip it as a duplicate."""
    events: list[AnyEvent] = []
    with path.open("rb") as f:
        for line in f:
            ev = parse_event(line)
            update: dict[str, object] = {"run_id": run_id, "event_id": uuid4()}
            if isinstance(ev, AlertMessage):
                update["alert_id"] = AlertMessage.make_id(ev.camera_id, run_id, ev.seq, ev.source)
            events.append(ev.model_copy(update=update))
    return [(t, list(group)) for t, group in groupby(events, key=lambda e: e.t)]


class _OpenAlerts:
    """Passes events on to the bus and remembers which alerts are still open."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self.open: dict[str, tuple[str, AlertMessage]] = {}  # alert_id -> (topic, last message)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def publish(self, topic: str, event: AnyEvent) -> None:
        await self._bus.publish(topic, event)
        if isinstance(event, AlertMessage):
            if event.event == "closed":
                self.open.pop(event.alert_id, None)
            else:
                self.open[event.alert_id] = (topic, event)

    async def close_all(self) -> None:
        for topic, last in self.open.values():
            update = {"event": "closed", "event_id": uuid4(), "emitted_at": datetime.now(UTC)}
            await self._bus.publish(topic, last.model_copy(update=update))
        self.open.clear()


class DemoPlayer:
    """Plays one recording at a time; starting another one stops the current one."""

    def __init__(self, bus: EventBus, topics: Mapping[str, str], folder: Path) -> None:
        self._bus, self._topics, self._folder = bus, topics, folder
        self._started = False
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    def path(self, camera_id: str) -> Path:
        return self._folder / f"{camera_id}.jsonl"

    async def play(self, camera_id: str) -> tuple[str, float]:
        """Start in the background. Returns (run id, duration in seconds)."""
        run_id = f"demo-{datetime.now(UTC):%Y%m%dT%H%M%S%f}"
        async with self._lock:
            batches = await asyncio.to_thread(load_recording, self.path(camera_id), run_id)
            await self._cancel()
            if not self._started:  # connect on first use: most deployments never play a demo
                try:
                    await self._bus.start()
                except Exception:
                    with contextlib.suppress(Exception):
                        await self._bus.stop()
                    raise
                self._started = True
            self._task = asyncio.create_task(self._run(batches, run_id), name="demo-player")
        return run_id, batches[-1][0] - batches[0][0] if batches else 0.0

    async def stop(self) -> None:
        async with self._lock:
            await self._cancel()
            if self._started:
                await self._bus.stop()
                self._started = False

    async def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self, batches: list[Batch], run_id: str) -> None:
        bus = _OpenAlerts(self._bus)
        try:
            stats = await replay(batches, bus, self._topics)
            logger.info("Demo %s done: %d alerts", run_id, len(stats.alerts))
        except Exception:
            logger.exception("Demo %s failed", run_id)
        finally:
            await bus.close_all()  # stopped halfway: no alert may stay open for ever
