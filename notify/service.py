"""The notifier: critical alert -> supervisor -> nobody answers -> manager.

    alert events --handle()--> incidents table --tick()--> messages
    button press --answers()-> incidents table --tick()--> "Sam is on it"

Reading alerts and sending messages only meet in the database. A slow or broken network
therefore never holds up the alert stream.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from PIL.Image import Image

from api.bus import AnyEvent, EventSource
from api.db import IncidentRow
from api.events import AlertMessage, TrackFrame
from api.maps import CameraMap
from notify.channels import Answer, Button, Channel, ChannelError
from notify.config import NotifyConfig
from notify.messages import alert_text, answered_text, summary_text
from notify.picture import draw_floor
from notify.store import IncidentStore, aware

logger = logging.getLogger(__name__)

TICK_S = 0.5
ACK = "ack:"


def _now() -> datetime:
    return datetime.now(UTC)


class Notifier:
    def __init__(
        self,
        store: IncidentStore,
        channel: Channel,
        supervisor: str,
        manager: str,
        cfg: NotifyConfig | None = None,
        maps: dict[str, CameraMap] | None = None,
        floors: dict[str, Image] | None = None,
        now: Callable[[], datetime] = _now,
    ) -> None:
        self.store, self.channel, self.cfg = store, channel, cfg or NotifyConfig()
        self.supervisor, self.manager = supervisor, manager
        self._maps, self._floors, self._now = maps or {}, floors or {}, now
        self._frames: dict[str, TrackFrame] = {}  # newest positions per camera
        self._pictures: dict[int, bytes] = {}  # incident id -> floor map
        self._retry_at: dict[int, datetime] = {}

    # ---------------------------------------------------------------- alerts in

    async def handle(self, ev: AnyEvent) -> IncidentRow | None:
        if isinstance(ev, TrackFrame):
            self._frames[ev.camera_id] = ev
            return None
        if not isinstance(ev, AlertMessage) or ev.severity != "CRITICAL" or ev.event == "closed":
            return None
        now = self._now()
        if (now - ev.emitted_at).total_seconds() > self.cfg.max_alert_age_s:
            logger.info("Alert %s is too old to send", ev.alert_id)
            return None
        row = await self.store.add(ev, self.channel.name, now, self.cfg.repeat_after_s)
        if row is not None:
            logger.info("Incident %d: %s", row.id, ev.alert_id)
            await self._draw(row)
        return row

    async def _draw(self, row: IncidentRow) -> None:
        frame = self._frames.get(row.camera_id)
        if not self.cfg.picture or frame is None or frame.run_id != row.run_id:
            return
        cam, floor = self._maps.get(row.camera_id), self._floors.get(row.camera_id)
        try:
            self._pictures[row.id] = await asyncio.to_thread(
                draw_floor, frame, row.track_ids, cam, floor
            )
        except Exception:  # a message without a picture is better than no message
            logger.exception("No floor map for incident %d", row.id)

    # ------------------------------------------------------------- messages out

    async def tick(self) -> None:
        """Send whatever is due now."""
        now = self._now()
        rows = await self.store.to_do(now - timedelta(seconds=self.cfg.give_up_after_s))
        active = {r.id for r in rows}
        self._pictures = {i: p for i, p in self._pictures.items() if i in active}
        self._retry_at = {i: t for i, t in self._retry_at.items() if i in active}
        for row in rows:
            if self._retry_at.get(row.id, now) > now:
                continue
            try:
                await self._advance(row, now)
            except ChannelError as exc:
                logger.warning("Incident %d not delivered: %s", row.id, exc)
                self._retry_at[row.id] = now + timedelta(seconds=exc.retry_after_s)
                await self.store.save(row.id, error=str(exc)[:300])

    async def _advance(self, row: IncidentRow, now: datetime) -> None:
        if row.acked_at is not None:
            for m in row.messages:
                await self.channel.edit(
                    m["chat"], m["id"], answered_text(m["text"], row), m["photo"]
                )
            await self.store.save(row.id, ack_shown=True, error=None)
            return
        # Checked first: if the supervisor cannot be reached, the manager still hears in time.
        if (now - aware(row.created_at)).total_seconds() >= self.cfg.escalate_after_s:
            await self._send(row, self.manager, to_manager=True)
        elif row.supervisor_sent_at is None:
            await self._send(row, self.supervisor, to_manager=False)

    async def _send(self, row: IncidentRow, chat: str, to_manager: bool) -> None:
        text = alert_text(row, self.cfg.escalate_after_s, to_manager)
        photo = self._pictures.get(row.id)
        button = Button("✋ I'm on it", f"{ACK}{row.id}")
        message_id = await self.channel.send(chat, text, button, photo)
        sent = {"chat": chat, "id": message_id, "text": text, "photo": photo is not None}
        column = "manager_sent_at" if to_manager else "supervisor_sent_at"
        await self.store.save(
            row.id, messages=[*row.messages, sent], error=None, **{column: self._now()}
        )
        logger.info("Incident %d sent to %s", row.id, "manager" if to_manager else "supervisor")

    # --------------------------------------------------------------- answers in

    async def answer(self, a: Answer) -> None:
        if a.chat_id not in (self.supervisor, self.manager):  # anybody can find a bot
            logger.warning("Answer from an unknown chat ignored")
            return
        number = a.data.removeprefix(ACK)
        if not a.data.startswith(ACK) or not number.isdecimal():
            return
        row, first = await self.store.acknowledge(int(number), a.by, self._now())
        if row is None:
            text = "This incident no longer exists."
        elif first:
            text = "Thank you. Everybody can see that you are on it."
        else:
            text = f"{row.acked_by} is already on it."
        await self.channel.reply(a, text)

    # ------------------------------------------------------------------ summary

    async def send_summary(self) -> None:
        until = self._now()
        since = until - timedelta(days=1)
        rows = await self.store.since(since)
        await self.channel.send(self.manager, summary_text(rows, since, until))

    # -------------------------------------------------------------------- loops

    async def run(self, source_factory: Callable[[], EventSource]) -> None:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._forever("alerts", lambda: self._read(source_factory())))
            tasks.create_task(self._forever("sender", self._tick_loop))
            tasks.create_task(self._forever("answers", self._answer_loop))
            tasks.create_task(self._forever("summary", self._summary_loop))

    async def _forever(self, name: str, loop: Callable) -> None:
        """One broken part must not stop the others: log, wait, start again."""
        while True:
            try:
                await loop()
            except ChannelError as exc:
                logger.warning("%s: %s", name, exc)
                await asyncio.sleep(exc.retry_after_s)
            except Exception:
                logger.exception("%s stopped, starting again in 5 s", name)
                await asyncio.sleep(5)

    async def _read(self, source: EventSource) -> None:
        try:
            await source.start()
            async for ev in source.events():
                await self.handle(ev)
                if isinstance(ev, AlertMessage):  # positions are not worth remembering
                    await source.commit()
        finally:
            await source.stop()

    async def _tick_loop(self) -> None:
        while True:
            await self.tick()
            await asyncio.sleep(TICK_S)

    async def _answer_loop(self) -> None:
        while True:
            for a in await self.channel.answers():
                try:
                    await self.answer(a)
                except ChannelError as exc:  # saved already; only the thank-you is missing
                    logger.warning("answer: %s", exc)

    async def _summary_loop(self) -> None:
        while True:
            at = self.cfg.next_summary(self._now())
            if at is None:
                await asyncio.sleep(3600)
                continue
            await asyncio.sleep(max(0.0, (at - self._now()).total_seconds()))
            await self.send_summary()
