"""LiveHub: fans events out to every connected WebSocket client.

Each client has a bounded queue. A slow client (e.g. a phone on bad Wi-Fi) loses its oldest
messages instead of slowing the consumer or using unbounded memory (backpressure by dropping).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from api.events import TrackFrame

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class LiveClient:
    camera_id: str | None  # None = all cameras
    queue: asyncio.Queue[str]
    dropped: int = 0

    def offer(self, payload: str) -> None:
        if self.queue.full():
            self.queue.get_nowait()  # drop the oldest
            self.dropped += 1
            if self.dropped in (1, 100) or self.dropped % 1000 == 0:
                logger.warning("Slow WebSocket client: %d messages dropped", self.dropped)
        self.queue.put_nowait(payload)


@dataclass
class LiveHub:
    queue_size: int = 256
    clients: set[LiveClient] = field(default_factory=set)
    latest_frames: dict[str, TrackFrame] = field(default_factory=dict)  # camera_id -> frame

    def connect(self, camera_id: str | None = None) -> LiveClient:
        client = LiveClient(camera_id, asyncio.Queue(maxsize=self.queue_size))
        self.clients.add(client)
        logger.info("WebSocket client connected (%d total)", len(self.clients))
        return client

    def disconnect(self, client: LiveClient) -> None:
        self.clients.discard(client)
        logger.info("WebSocket client left (%d total)", len(self.clients))

    def remember(self, frame: TrackFrame) -> None:
        self.latest_frames[frame.camera_id] = frame

    def snapshot_frames(self, camera_id: str | None = None) -> list[TrackFrame]:
        return [f for c, f in self.latest_frames.items() if camera_id in (None, c)]

    def broadcast(self, camera_id: str, payload: str) -> None:
        for client in self.clients:
            if client.camera_id in (None, camera_id):
                client.offer(payload)
