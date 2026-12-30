"""The live camera: newest picture only, safe when the camera fails, honest about its setup."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from api.bus import InMemoryBus
from api.consumer import EventProcessor
from api.db import create_all, make_engine, make_sessionmaker
from api.events import AlertMessage, TrackFrame
from api.hub import LiveHub
from api.replay import EventBuilder, TrackRow, build_engine
from api.store import AlertFilter, AlertStore
from core.config import Settings, load_yaml
from notify.messages import is_test
from vision.io.live import CameraLost, LiveCamera
from vision.io.synthetic import make_synthetic_video
from vision.io.video import VideoReader, safe_name
from vision.live import PictureSender, SetupError, Source, SpeedMeter, ground_plane, pick_source
from vision.live import watch as watch_camera

TOPICS = {"alerts": "a", "tracks": "t"}
SECRET_URL = "rtsp://admin:hunter2@10.0.0.9:554/ch1?token=abc"


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_synthetic_video(tmp_path_factory.mktemp("v") / "clip.mp4", num_frames=30)


def test_a_slow_reader_gets_the_newest_picture(clip: Path) -> None:
    seen = []
    with LiveCamera(str(clip)) as cam, pytest.raises(CameraLost, match="ended"):
        while True:
            seen.append(cam.next())
            time.sleep(0.2)  # slower than the 30 fps of the clip
    index = [f.index for f in seen]
    assert index == sorted(set(index)) and len(index) < 12  # pictures were dropped
    assert index[-1] == 29  # but never the last one
    assert seen[-1].timestamp_s == pytest.approx(29 / 30, abs=0.3)  # wall clock, not behind


def test_max_fps(clip: Path) -> None:
    n = 0
    with LiveCamera(str(clip), max_fps=5) as cam, pytest.raises(CameraLost):
        while True:
            cam.next()
            n += 1
    assert 4 <= n <= 7


def test_a_silent_camera_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LiveCamera, "_read", lambda self: self._stop.wait(5))
    with LiveCamera("rtsp://x/") as cam, pytest.raises(CameraLost, match="no picture"):
        cam.next(timeout_s=0.05)


def _row(tid: int, cls: str, x: float, t: float, i: int) -> TrackRow:
    v = 2.0 if cls == "forklift" else 0.0
    return TrackRow(i, t, tid, cls, 0, 0, 50, 50, x, 0.0, v, 0.0, v, 0.0)


def test_alerts_close_when_the_camera_is_lost() -> None:
    """A forklift drives at a person; then the camera dies in the middle of the danger."""

    class Camera:
        i = 0

        def next(self, timeout_s: float) -> SimpleNamespace:
            self.i += 1
            if self.i > 15:
                raise CameraLost("gone")
            image = np.zeros((40, 60, 3), np.uint8)
            return SimpleNamespace(index=self.i, timestamp_s=self.i * 0.1, image=image)

    def process(f: SimpleNamespace) -> tuple[None, list[TrackRow]]:
        if f.index == 1:
            return None, []  # an empty floor must be sent too
        t = f.timestamp_s
        rows = [_row(1, "forklift", 2 * t, t, f.index), _row(2, "person", 5.0, t, f.index)]
        return None, rows

    sent: list[object] = []

    class Bus(InMemoryBus):
        async def publish(self, topic: str, event: object) -> None:
            sent.append(event)

    class Broken:
        async def send(self, *a: object) -> bool:
            return False  # no pictures: the alerts must still come

    builder = EventBuilder(*build_engine(load_yaml("configs/risk.yaml")), "cam", "live-1")
    n = asyncio.run(
        watch_camera(Camera(), SimpleNamespace(process=process), builder, Bus(), TOPICS, Broken())
    )
    assert n == 15
    frames = [e for e in sent if isinstance(e, TrackFrame)]
    assert len(frames) == 15 and frames[0].objects == []
    alerts = [e.event for e in sent if isinstance(e, AlertMessage)]
    assert alerts[0] == "opened" and alerts[-1] == "closed"
    assert alerts.count("opened") == alerts.count("closed")


def test_addresses_never_show_the_password() -> None:
    assert safe_name(SECRET_URL) == "rtsp://10.0.0.9/..."
    assert safe_name("clip.mp4") == "clip.mp4"
    with pytest.raises(RuntimeError) as e:
        VideoReader("http://admin:hunter2@127.0.0.1:9/x").open()
    assert "hunter2" not in str(e.value)


def test_another_camera_needs_its_own_floor_points(tmp_path: Path) -> None:
    cams = load_yaml("configs/stream.yaml")["cameras"]
    cam = cams["Live_Camera"]
    for path in (SECRET_URL, str(tmp_path / "other.mp4")):
        with pytest.raises(SetupError, match="floor points"):
            ground_plane(cam, Source(path, False), cams, tmp_path)
    points = [
        {"pixel": [0, 100], "meters": [0, 0]},
        {"pixel": [100, 100], "meters": [10, 0]},
        {"pixel": [100, 0], "meters": [10, 10]},
        {"pixel": [0, 0], "meters": [0, 10]},
    ]
    plane = ground_plane({**cam, "floor_points": points}, Source(SECRET_URL, False), cams, tmp_path)
    assert plane.image_to_world([[50, 50]])[0] == pytest.approx([5, 5])
    with pytest.raises(SetupError, match="at least 4"):
        ground_plane({"floor_points": points[:3]}, Source(SECRET_URL, False), cams, tmp_path)


def test_which_source(clip: Path, tmp_path: Path) -> None:
    cam = {"source": str(clip)}
    settings = Settings(_env_file=None, data_dir=tmp_path, camera_url=SECRET_URL)
    assert pick_source(None, cam, settings) == Source(SECRET_URL, is_test=False)
    assert pick_source(str(clip), cam, settings).is_test  # a file: messages are marked as test
    assert pick_source(None, cam, Settings(_env_file=None, camera_url="")).path == str(clip)
    with pytest.raises(SetupError, match="not found"):
        pick_source("nope.mp4", cam, settings)


def test_a_video_as_camera_is_marked_as_test() -> None:
    def row(run: str) -> SimpleNamespace:
        return SimpleNamespace(camera_id="Live_Camera", run_id=run)

    assert is_test(row("test-1")) and not is_test(row("live-1"))


def test_pictures_log_in_again_when_the_session_ended() -> None:
    calls = []

    def api(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path == "/login":
            return httpx.Response(204, headers={"set-cookie": "safefloor_session=x"})
        return httpx.Response(204 if "safefloor_session" in req.headers.get("cookie", "") else 401)

    async def go() -> None:
        async with httpx.AsyncClient(
            base_url="http://api", transport=httpx.MockTransport(api)
        ) as client:
            assert await PictureSender(client, "pw").send("cam", "r", 1, b"x")
        async with httpx.AsyncClient(
            base_url="http://api", transport=httpx.MockTransport(api)
        ) as client:
            assert not await PictureSender(client).send("cam", "r", 1, b"x")

    asyncio.run(go())
    assert calls[:3] == ["/cameras/cam/pictures/r/1", "/login", "/cameras/cam/pictures/r/1"]


def test_speed_is_measured() -> None:
    meter = SpeedMeter(window_s=2.0)
    speeds = [s for i in range(41) if (s := meter.add(i * 0.25)) is not None]
    assert speeds and speeds == pytest.approx([4.0] * len(speeds))


def test_alerts_of_a_killed_camera_are_closed(tmp_path: Path) -> None:
    async def go() -> None:
        engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/t.db")
        await create_all(engine)
        store = AlertStore(make_sessionmaker(engine))
        p = EventProcessor(store, LiveHub())
        now = datetime.now(UTC)

        def opened(cam: str) -> AlertMessage:
            return AlertMessage(
                camera_id=cam,
                run_id="r",
                t=5.0,
                frame=9,
                event="opened",
                alert_id=AlertMessage.make_id(cam, "r", 1, "forecast"),
                seq=1,
                source="forecast",
                horizon_s=3.0,
                kind="collision",
                severity="CRITICAL",
                track_ids=[1, 2],
                start_t=4.0,
                end_t=5.0,
            )

        for cam in ("dead", "alive", "recording"):
            await p.handle(opened(cam))
        assert await p.close_abandoned(["dead", "alive"]) == 0  # just started: wait
        p.started_at = now - timedelta(seconds=60)
        await p.handle(TrackFrame(camera_id="alive", run_id="r", t=6, frame=10, objects=[]))
        client = p.hub.connect("dead")
        assert await p.close_abandoned(["dead", "alive"]) == 1
        rows, _ = await store.list_alerts(AlertFilter(status="open"))
        assert {r.camera_id for r in rows} == {"alive", "recording"}
        assert '"closed"' in client.queue.get_nowait()  # open dashboards hear it: siren off
        assert await p.close_abandoned(["dead", "alive"]) == 0
        await engine.dispose()

    asyncio.run(go())
