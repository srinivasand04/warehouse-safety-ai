"""Event bus: where producers publish events.

KafkaBus      real broker (aiokafka). Message key = camera_id, so one camera's events stay
              ordered within a partition.
InMemoryBus   same interface, no broker: tests, `--dry-run`, and the API without Kafka.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable
from typing import Protocol

from pydantic import ValidationError

from api.events import AlertMessage, TrackFrame, dump_event, parse_event

logger = logging.getLogger(__name__)

AnyEvent = TrackFrame | AlertMessage


class EventBus(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def publish(self, topic: str, event: AnyEvent) -> None: ...


class EventSource(Protocol):
    """Consumer side: yields events; `commit()` marks everything yielded so far as done."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def events(self) -> AsyncIterator[AnyEvent]: ...
    async def commit(self) -> None: ...


class InMemoryBus:
    """Keeps every published event; subscribers get their own queue per topic."""

    def __init__(self) -> None:
        self.published: list[tuple[str, AnyEvent]] = []
        self._subscribers: dict[str, list[asyncio.Queue[AnyEvent]]] = defaultdict(list)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def publish(self, topic: str, event: AnyEvent) -> None:
        self.published.append((topic, event))
        for q in self._subscribers.get(topic, []):
            q.put_nowait(event)

    def subscribe(self, *topics: str) -> asyncio.Queue[AnyEvent]:
        """One queue that receives every event published to any of `topics`."""
        q: asyncio.Queue[AnyEvent] = asyncio.Queue()
        for topic in topics:
            self._subscribers[topic].append(q)
        return q

    def source(self, *topics: str) -> InMemorySource:
        return InMemorySource(self.subscribe(*topics))


class InMemorySource:
    def __init__(self, queue: asyncio.Queue[AnyEvent]) -> None:
        self._queue = queue

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def events(self) -> AsyncIterator[AnyEvent]:
        while True:
            yield await self._queue.get()

    async def commit(self) -> None:
        return None


class KafkaBus:
    """Async Kafka producer. Sends are batched (linger_ms); `stop()` flushes."""

    def __init__(
        self,
        bootstrap_servers: str,
        client_id: str = "safefloor",
        topics: Iterable[str] = (),
        partitions: int = 3,
        linger_ms: int = 5,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.client_id = client_id
        self.topics = list(topics)
        self.partitions = partitions
        self.linger_ms = linger_ms
        self._producer = None

    async def _ensure_topics(self) -> None:
        """Create missing topics up front (auto-create works too, but logs errors meanwhile)."""
        from aiokafka.admin import AIOKafkaAdminClient, NewTopic

        admin = AIOKafkaAdminClient(bootstrap_servers=self.bootstrap_servers)
        await admin.start()
        try:
            missing = set(self.topics) - set(await admin.list_topics())
            if missing:
                await admin.create_topics(
                    [
                        NewTopic(t, num_partitions=self.partitions, replication_factor=1)
                        for t in sorted(missing)
                    ]
                )
                logger.info("Created Kafka topics: %s", ", ".join(sorted(missing)))
        finally:
            await admin.close()

    async def start(self) -> None:
        from aiokafka import AIOKafkaProducer  # optional dependency: pip install -e .[api]

        if self.topics:
            await self._ensure_topics()
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            client_id=self.client_id,
            linger_ms=self.linger_ms,
            acks=1,
        )
        await self._producer.start()
        logger.info("Kafka producer connected to %s", self.bootstrap_servers)

    async def stop(self) -> None:
        if self._producer is not None:
            await self._producer.stop()  # flushes pending batches
            self._producer = None

    async def publish(self, topic: str, event: AnyEvent) -> None:
        if self._producer is None:
            raise RuntimeError("KafkaBus.start() was not called")
        await self._producer.send(
            topic,
            value=dump_event(event),
            key=event.camera_id.encode("utf-8"),
            headers=[("type", event.type.encode("ascii"))],
        )


class KafkaSource:
    """Kafka consumer group. Offsets are committed by the caller after the events are stored,
    so a crash replays a few events instead of losing them (the store ignores duplicates)."""

    def __init__(
        self,
        bootstrap_servers: str,
        topics: Iterable[str],
        group_id: str,
        auto_offset_reset: str = "latest",
        client_id: str = "safefloor-api",
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topics = list(topics)
        self.group_id = group_id
        self.auto_offset_reset = auto_offset_reset
        self.client_id = client_id
        self._consumer = None

    async def start(self) -> None:
        from aiokafka import AIOKafkaConsumer

        self._consumer = AIOKafkaConsumer(
            *self.topics,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.group_id,
            client_id=self.client_id,
            auto_offset_reset=self.auto_offset_reset,
            enable_auto_commit=False,
        )
        await self._consumer.start()
        logger.info(
            "Kafka consumer group %s subscribed to %s", self.group_id, ", ".join(self.topics)
        )

    async def stop(self) -> None:
        if self._consumer is not None:
            await self._consumer.stop()
            self._consumer = None

    async def events(self) -> AsyncIterator[AnyEvent]:
        if self._consumer is None:
            raise RuntimeError("KafkaSource.start() was not called")
        async for msg in self._consumer:
            try:
                yield parse_event(msg.value)
            except ValidationError as exc:  # poison message: log and skip, never block the stream
                logger.warning(
                    "Skipping invalid event %s[%d]@%d: %s",
                    msg.topic,
                    msg.partition,
                    msg.offset,
                    exc.errors()[:1],
                )

    async def commit(self) -> None:
        if self._consumer is not None:
            await self._consumer.commit()
