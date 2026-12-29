"""Notifier: who is told, when, and what happens if something fails."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.bus import InMemoryBus
from api.db import create_all, make_engine, make_sessionmaker
from api.events import AlertMessage, TrackFrame, TrackPoint
from api.main import create_app
from api.maps import CameraMap
from core.config import PROJECT_ROOT, Settings, load_yaml
from notify.channels import Answer, Button, ChannelError, LogChannel, TelegramChannel
from notify.config import NotifyConfig
from notify.main import make_channel
from notify.messages import summary_text
from notify.picture import draw_floor, load_floor
from notify.service import Notifier
from notify.setup import find_chats
from notify.store import IncidentStore

T0 = datetime(2026, 12, 24, 10, 0, tzinfo=UTC)
TOKEN = "123:SECRET"


class FakeChannel:
    name = "telegram"

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, Button | None, bytes | None]] = []
        self.edits: list[tuple[str, int, str]] = []
        self.replies: list[str] = []
        self.fail: ChannelError | None = None

    async def send(self, chat_id, text, button=None, photo=None) -> int:
        if self.fail:
            raise self.fail
        self.sent.append((chat_id, text, button, photo))
        return len(self.sent)

    async def edit(self, chat_id, message_id, text, photo) -> None:
        if self.fail:
            raise self.fail
        self.edits.append((chat_id, message_id, text))

    async def answers(self) -> list[Answer]:
        return []

    async def reply(self, answer, text) -> None:
        self.replies.append(text)

    async def close(self) -> None:
        return None


class World:
    """A notifier with a clock that the test moves."""

    def __init__(self, store: IncidentStore) -> None:
        self.now, self.channel, self.store = T0, FakeChannel(), store
        self.n = self.restart()

    def restart(self) -> Notifier:
        self.n = Notifier(self.store, self.channel, "sup", "man", now=lambda: self.now)
        return self.n

    async def after(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)
        await self.n.tick()

    def alert(self, event: str = "opened", severity: str = "CRITICAL", **kw: Any) -> AlertMessage:
        base: dict[str, Any] = dict(
            camera_id="cam1", run_id="r1", t=1.0, frame=10, event=event, seq=1, kind="collision",
            severity=severity, track_ids=[1, 2], start_t=1.0, end_t=1.0, min_ttc_s=0.9,
            location_m=(5.0, -5.0), emitted_at=self.now, alert_id="cam1:r1:1",
        )  # fmt: skip
        return AlertMessage(**(base | kw))

    def answer(self, by: str = "Sam", chat: str = "sup", data: str = "ack:1") -> Answer:
        return Answer("q1", chat, by, data)


def play(tmp_path: Path, story: Callable[[World], Any]) -> None:
    async def go() -> None:
        engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/n.db")
        await create_all(engine)
        try:
            await story(World(IncidentStore(make_sessionmaker(engine))))
        finally:
            await engine.dispose()

    asyncio.run(go())


def test_supervisor_then_manager_then_answer(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        await w.n.handle(w.alert())
        await w.after(0.5)
        [(chat, text, button, _)] = w.channel.sent
        assert chat == "sup" and "Forklift #1 and person #2" in text and "TEST" not in text
        assert button is not None and button.data == "ack:1"
        await w.after(100)
        assert len(w.channel.sent) == 1  # not yet
        await w.after(20)
        await w.after(20)
        assert [s[0] for s in w.channel.sent] == ["sup", "man"]  # once
        assert "Nobody answered for 2 min" in w.channel.sent[1][1]
        await w.n.answer(w.answer("Sam", "man"))
        await w.after(1)
        await w.after(1)
        assert [(e[0], e[1]) for e in w.channel.edits] == [("sup", 1), ("man", 2)]
        assert all("Sam is on it (after 2 min)" in e[2] for e in w.channel.edits)

    play(tmp_path, story)


def test_an_answer_stops_the_manager_message(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        await w.n.handle(w.alert())
        await w.after(0.5)
        await w.n.answer(w.answer("Sam"))
        await w.n.answer(w.answer("Kim", "man"))
        assert w.channel.replies[1] == "Sam is already on it."
        await w.after(300)
        assert [s[0] for s in w.channel.sent] == ["sup"]
        assert (await w.store.latest())[0].acked_by == "Sam"

    play(tmp_path, story)


def test_only_new_critical_alerts_are_sent_once(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        assert await w.n.handle(w.alert(severity="WARNING")) is None
        assert await w.n.handle(w.alert("closed")) is None
        late = w.alert(emitted_at=w.now - timedelta(minutes=5))
        assert await w.n.handle(late) is None  # the service was off: too late to act on
        assert await w.n.handle(w.alert("escalated")) is not None
        early = w.alert(source="forecast", horizon_s=3.0, alert_id="cam1:r1:f1")
        assert await w.n.handle(early) is None  # rule and forecast: the same danger
        assert await w.n.handle(w.alert(track_ids=[1, 3])) is not None  # another person
        w.now += timedelta(seconds=301)
        assert await w.n.handle(w.alert()) is not None  # much later: a new incident

    play(tmp_path, story)


def test_failed_messages_are_tried_again_and_survive_a_restart(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        w.channel.fail = ChannelError("sendMessage: ConnectError", retry_after_s=5)
        await w.n.handle(w.alert())
        await w.after(0)
        assert (await w.store.latest())[0].error == "sendMessage: ConnectError"
        w.channel.fail = None
        await w.after(1)
        assert w.channel.sent == []  # waits as long as Telegram asked for
        w.restart()
        await w.after(1)
        assert [s[0] for s in w.channel.sent] == ["sup"]
        assert (await w.store.latest())[0].error is None

    play(tmp_path, story)


def test_manager_is_told_in_time_when_the_supervisor_cannot_be_reached(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        w.channel.fail = ChannelError("chat not found")
        await w.n.handle(w.alert())
        await w.after(0)
        w.channel.fail = None
        await w.after(120)
        assert [s[0] for s in w.channel.sent] == ["man"]

    play(tmp_path, story)


def test_strangers_and_bad_data_are_ignored(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        await w.n.handle(w.alert())
        await w.n.answer(w.answer(chat="stranger"))
        for data in ("", "ack:", "ack:x", "other:1", "ack:²"):
            await w.n.answer(w.answer(data=data))
        assert (await w.store.latest())[0].acked_at is None
        await w.n.answer(w.answer(data="ack:99"))
        assert w.channel.replies == ["This incident no longer exists."]

    play(tmp_path, story)


def _frame(camera: str = "cam1") -> TrackFrame:
    return TrackFrame(
        camera_id=camera,
        run_id="r1",
        t=1.0,
        frame=10,
        objects=[
            TrackPoint(track_id=1, cls="forklift", x_m=0.0, y_m=0.0),
            TrackPoint(track_id=2, cls="person", x_m=4.0, y_m=2.0),
        ],
    )


def test_message_has_a_floor_map_and_marks_simulations(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        await w.n.handle(_frame("Sim_X"))
        await w.n.handle(w.alert(camera_id="Sim_X"))
        await w.after(0.5)
        _, text, _, photo = w.channel.sent[0]
        assert "TEST, simulated" in text
        assert photo is not None and photo[:2] == b"\xff\xd8"  # JPEG

    play(tmp_path, story)


def test_picture_puts_north_up_and_circles_the_people() -> None:
    img = Image.open(io.BytesIO(draw_floor(_frame(), [1, 2]))).convert("RGB")
    k = 900 / 10  # x from -3 to 7
    assert img.size == (900, round(8 * k))
    r, g, b = img.getpixel((round(7 * k), round(3 * k)))  # person, green: upper right
    assert g > 180 and r < 80
    r, g, b = img.getpixel((round(3 * k), round(5 * k)))  # forklift, orange: lower left
    assert r > 220 and b < 80


def test_floor_plan_is_cut_out_the_right_way_up(tmp_path: Path) -> None:
    # 10 px per meter, world (0, 0) in the lower left corner; the area x 5..10, y 10..20 is red
    plan = Image.new("RGB", (200, 200), "blue")
    plan.paste("red", (50, 0, 100, 100))
    plan.save(tmp_path / "plan.png")
    cam = CameraMap(
        camera_id="cam1",
        has_image=True,
        image_height_px=200,
        scale_px_per_m=10,
        offset_m=(0, 0),
        view_bounds_m=(5, 10, 5, 15),
    )
    floor = load_floor(cam, tmp_path / "plan.png")
    assert floor is not None and floor.size == (900, 1800)
    top, bottom = floor.getpixel((450, 400)), floor.getpixel((450, 1400))
    assert top[0] > top[2] and bottom[2] > bottom[0]


def test_summary_counts_real_incidents_only(tmp_path: Path) -> None:
    async def story(w: World) -> None:
        await w.n.handle(w.alert())
        await w.n.handle(w.alert(track_ids=[1, 3]))
        await w.n.handle(w.alert(camera_id="Staged_X"))
        w.now += timedelta(seconds=30)
        await w.n.answer(w.answer())
        await w.n.send_summary()
        chat, text, *_ = w.channel.sent[-1]
        assert chat == "man"
        for line in ("incidents: 2", "Answered: 1 of 2", "answer: 30 s", "cam1 (2)", "1 simulated"):
            assert line in text

    play(tmp_path, story)
    assert "No critical incidents" in summary_text([], T0, T0)


def test_config() -> None:
    cfg = NotifyConfig.from_dict(load_yaml("configs/notify.yaml"))
    assert cfg.escalate_after_s == 120
    cfg = NotifyConfig(summary_at="18:00", timezone="Asia/Kolkata")  # 18:00 = 12:30 UTC
    assert cfg.next_summary(T0) == T0.replace(hour=12, minute=30)
    assert cfg.next_summary(T0.replace(hour=13)) == T0.replace(day=25, hour=12, minute=30)
    assert NotifyConfig().next_summary(T0) is None
    for bad in ({"escalate_after_s": 0}, {"typo": 1}, {"summary_at": "25:00"}):
        with pytest.raises(ValueError):
            NotifyConfig.from_dict(bad)


def test_api_shows_and_answers_incidents(tmp_path: Path) -> None:
    url = f"sqlite+aiosqlite:///{tmp_path}/n.db"
    play(tmp_path, lambda w: w.n.handle(w.alert()))
    cfg = {"kafka": {"topics": {"alerts": "a", "tracks": "t"}}, "api": {}}
    settings = Settings(_env_file=None, event_bus="memory", database_url=url)
    with TestClient(create_app(settings, cfg, InMemoryBus())) as client:
        [row] = client.get("/incidents", params={"camera_id": "cam1"}).json()
        assert row["escalate_at"] == "2026-12-24T10:02:00Z" and "messages" not in row
        assert client.get("/incidents", params={"camera_id": "other"}).json() == []
        r = client.post(f"/incidents/{row['id']}/ack", json={"by": "Sam"})
        assert r.json()["acked_by"] == "Sam"
        r = client.post(f"/incidents/{row['id']}/ack", json={"by": "Kim"})
        assert r.json()["acked_by"] == "Sam"
        assert client.post("/incidents/99/ack", json={}).status_code == 404


# ------------------------------------------------------------- Telegram over HTTP


class TelegramServer:
    """Answers like the Bot API and keeps what it received."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bytes]] = []
        self.updates: list[dict[str, Any]] = []
        self.error: dict[str, Any] | None = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                _, bot, method = self.path.split("/")
                assert bot == f"bot{TOKEN}"
                outer.calls.append((method, body))
                result: Any = {"message_id": 5}
                if method == "getUpdates":
                    result, outer.updates = outer.updates, []
                reply = outer.error or {"ok": True, "result": result}
                self.send_response(200 if reply["ok"] else 400)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *args: Any) -> None:
                return None

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server() -> Iterator[TelegramServer]:
    s = TelegramServer()
    yield s
    s.http.shutdown()
    s.http.server_close()


def test_telegram_requests(server: TelegramServer) -> None:
    server.updates = [
        {
            "update_id": 41,
            "callback_query": {
                "id": "q",
                "from": {"first_name": "Sam"},
                "message": {"chat": {"id": 77}},
                "data": "ack:1",
            },
        }
    ]

    async def go() -> None:
        t = TelegramChannel(TOKEN, server.url)
        assert await t.send("77", "hello", Button("ok", "ack:1")) == 5
        await t.send("77", "hello", photo=b"PNGDATA")
        await t.edit("77", 5, "done", photo=True)
        assert await t.answers() == [Answer("q", "77", "Sam", "ack:1")]
        await t.answers()
        await t.close()

    asyncio.run(go())
    names = [c[0] for c in server.calls]
    assert names == ["sendMessage", "sendPhoto", "editMessageCaption", "getUpdates", "getUpdates"]
    assert b"callback_data" in server.calls[0][1] and b"PNGDATA" in server.calls[1][1]
    assert b"offset=42" in server.calls[4][1]  # the first answer is confirmed


def test_errors_and_logs_never_show_the_key(
    server: TelegramServer, caplog: pytest.LogCaptureFixture
) -> None:
    async def error_of(url: str) -> ChannelError:
        t = TelegramChannel(TOKEN, url)
        with pytest.raises(ChannelError) as e:
            await t.send("77", "hello")
        await t.close()
        return e.value

    caplog.set_level(logging.INFO)
    server.error = {
        "ok": False,
        "description": "Too Many Requests",
        "parameters": {"retry_after": 9},
    }
    busy = asyncio.run(error_of(server.url))
    assert busy.retry_after_s == 9 and "Too Many Requests" in str(busy)
    down = asyncio.run(error_of("http://127.0.0.1:1"))
    assert down.__cause__ is None and down.__suppress_context__
    assert "SECRET" not in f"{busy} {down} {caplog.text}"


def test_setup_finds_the_chat_id(server: TelegramServer) -> None:
    server.updates = [{"update_id": 1, "message": {"chat": {"id": 77, "first_name": "Sam"}}}]

    async def go() -> dict[str, str]:
        t = TelegramChannel(TOKEN, server.url)
        try:
            return await find_chats(t, 5)
        finally:
            await t.close()

    assert asyncio.run(go()) == {"77": "Sam"}


def test_without_a_key_messages_are_only_logged() -> None:
    assert isinstance(make_channel(Settings(_env_file=None)), LogChannel)
    half = Settings(_env_file=None, telegram_bot_token=TOKEN)
    assert isinstance(make_channel(half), LogChannel)
    text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "TELEGRAM_BOT_TOKEN=\n" in text.replace("\r\n", "\n")  # never a real key
