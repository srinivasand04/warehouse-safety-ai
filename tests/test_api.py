"""API tests: in-memory bus + SQLite, no Docker needed."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.bus import InMemoryBus
from api.consumer import EventProcessor
from api.events import AlertMessage, TrackFrame, TrackPoint
from api.hub import LiveHub
from api.main import create_app
from core.config import Settings

TOPICS = {"alerts": "t.alerts", "tracks": "t.tracks"}
CFG: dict[str, Any] = {"kafka": {"client_id": "test", "topics": TOPICS}, "api": {}}


def alert(event: str = "opened", seq: int = 1, **kw: Any) -> AlertMessage:
    base: dict[str, Any] = dict(
        camera_id="cam1",
        run_id="r1",
        t=1.0,
        frame=10,
        event=event,
        alert_id=AlertMessage.make_id(kw.get("camera_id", "cam1"), "r1", seq),
        seq=seq,
        kind="collision",
        severity="WARNING",
        track_ids=[1, 2],
        start_t=0.7,
        end_t=1.0,
        min_ttc_s=1.5,
        min_distance_m=2.5,
        reasons=["TTC < 2s"],
        location_m=(1.0, 2.0),
    )
    return AlertMessage(**(base | kw))


def frame(t: float = 1.0, camera_id: str = "cam1", **kw: Any) -> TrackFrame:
    return TrackFrame(
        camera_id=camera_id,
        run_id="r1",
        t=t,
        frame=int(t * 10),
        objects=[
            TrackPoint(track_id=1, cls="forklift", x_m=0.0, y_m=0.0),
            TrackPoint(track_id=2, cls="person", x_m=1.0, y_m=2.0),
        ],
        **kw,
    )


class Api:
    """TestClient + a way to publish onto the app's in-memory bus (on the app's event loop)."""

    def __init__(self, client: TestClient, bus: InMemoryBus) -> None:
        self.client, self.bus = client, bus

    def publish(self, *events: AlertMessage | TrackFrame) -> None:
        for ev in events:
            topic = TOPICS["tracks"] if isinstance(ev, TrackFrame) else TOPICS["alerts"]
            self.client.portal.call(self.bus.publish, topic, ev)

    def wait_processed(self, n: int, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while self.client.app.state.processor.processed < n:
            assert time.monotonic() < deadline, "consumer did not process the events in time"
            time.sleep(0.01)

    def get(self, url: str, **params: Any) -> Any:
        r = self.client.get(url, params=params)
        assert r.status_code == 200, r.text
        return r.json()


@pytest.fixture
def api(tmp_path: Path) -> Iterator[Api]:
    settings = Settings(
        _env_file=None, event_bus="memory", database_url=f"sqlite+aiosqlite:///{tmp_path}/t.db"
    )
    bus = InMemoryBus()
    with TestClient(create_app(settings, CFG, bus)) as client:
        yield Api(client, bus)


def test_health_without_kafka(api: Api) -> None:
    body = api.get("/health")
    assert body["status"] == "ok" and body["database"] is True
    assert body["bus"] == "memory" and body["consumer"] == "running"


def test_alert_lifecycle_is_stored_and_merged(api: Api) -> None:
    api.publish(
        alert("opened"),
        alert(
            "escalated",
            severity="CRITICAL",
            t=1.5,
            end_t=1.5,
            min_ttc_s=0.8,
            reasons=["TTC < 2s", "TTC < 1s"],
        ),
        alert("closed", severity="CRITICAL", t=3.0, end_t=2.0, min_ttc_s=0.9, location_m=None),
    )
    api.wait_processed(3)

    page = api.get("/alerts")
    assert page["total"] == 1
    a = page["items"][0]
    assert a["alert_id"] == "cam1:r1:1" and a["status"] == "closed"
    assert a["severity"] == "CRITICAL" and a["min_ttc_s"] == 0.8  # min over all events
    assert a["reasons"] == ["TTC < 2s", "TTC < 1s"] and a["duration_s"] == 1.3
    assert a["location_m"] == [1.0, 2.0]  # a closed event without location keeps the last one

    detail = api.get("/alerts/cam1:r1:1")
    assert [e["event"] for e in detail["events"]] == ["opened", "escalated", "closed"]


def test_duplicate_delivery_is_ignored(api: Api) -> None:
    ev = alert("opened")
    api.publish(ev, ev, frame())  # Kafka at-least-once: same event_id twice
    api.wait_processed(2)  # 1 alert + 1 frame; the duplicate does not count
    assert len(api.get("/alerts/cam1:r1:1")["events"]) == 1


def test_filters_pagination_and_stats(api: Api) -> None:
    api.publish(
        alert(seq=1),
        alert(seq=2, severity="CRITICAL"),
        alert(seq=3, kind="zone", zone="dock_lane", track_ids=[5]),
        alert(seq=1, camera_id="cam2"),
        alert("closed", seq=1),
    )
    api.wait_processed(5)
    assert api.get("/alerts", severity="CRITICAL")["total"] == 1
    assert api.get("/alerts", camera_id="cam2")["items"][0]["alert_id"] == "cam2:r1:1"
    assert api.get("/alerts", status="open")["total"] == 3
    page = api.get("/alerts", limit=2, offset=0)
    assert page["total"] == 4 and len(page["items"]) == 2

    s = api.get("/stats")
    assert s["total"] == 4 and s["open"] == 3
    assert s["by_severity"] == {"WARNING": 3, "CRITICAL": 1}
    assert s["by_kind"] == {"collision": 3, "zone": 1}
    assert api.get("/stats", camera_id="cam1")["total"] == 3


def test_errors(api: Api) -> None:
    assert api.client.get("/alerts/nope").status_code == 404
    assert api.client.get("/alerts", params={"severity": "LOW"}).status_code == 422
    assert api.client.get("/alerts", params={"limit": 0}).status_code == 422


def test_websocket_snapshot_then_live_updates(api: Api) -> None:
    api.publish(alert(seq=7), frame(t=0.5))
    api.wait_processed(2)
    with api.client.websocket_connect("/ws/live") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert [a["alert_id"] for a in snap["open_alerts"]] == ["cam1:r1:7"]
        assert snap["frames"][0]["t"] == 0.5

        api.publish(frame(t=1.0), alert("escalated", seq=7, severity="CRITICAL"))
        tracks = ws.receive_json()
        assert tracks["type"] == "tracks" and len(tracks["objects"]) == 2
        upd = ws.receive_json()
        assert upd["type"] == "alert_update" and upd["event"]["event"] == "escalated"
        assert upd["alert"]["severity"] == "CRITICAL" and upd["alert"]["status"] == "open"


def test_websocket_camera_filter(api: Api) -> None:
    with api.client.websocket_connect("/ws/live?camera_id=cam2") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        api.publish(frame(camera_id="cam1"), frame(t=2.0, camera_id="cam2"))
        assert ws.receive_json()["camera_id"] == "cam2"  # cam1's frame was not sent


# ------------------------------------------------------------------ units


def test_slow_client_drops_oldest_messages() -> None:
    async def go() -> tuple[list[str], int]:
        hub = LiveHub(queue_size=2)
        c = hub.connect()
        for i in range(5):
            hub.broadcast("cam", str(i))
        return [c.queue.get_nowait() for _ in range(c.queue.qsize())], c.dropped

    assert asyncio.run(go()) == (["3", "4"], 3)


def test_stale_positions_are_not_pushed() -> None:
    async def go() -> int:
        hub = LiveHub()
        c = hub.connect()
        proc = EventProcessor(store=None, hub=hub, max_track_age_s=5)  # type: ignore[arg-type]
        await proc.handle(frame(emitted_at=datetime.now(UTC) - timedelta(seconds=60)))
        await proc.handle(frame())
        return c.queue.qsize()

    assert asyncio.run(go()) == 1


def test_alembic_migration_matches_models(tmp_path: Path) -> None:
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from sqlalchemy import create_engine

    from api.db import Base
    from core.config import PROJECT_ROOT

    db = tmp_path / "m.db"
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.attributes["url"] = f"sqlite+aiosqlite:///{db}"
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")

    engine = create_engine(f"sqlite:///{db}")
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    assert diff == [], f"api/db.py and the migrations differ: {diff}"
    command.downgrade(cfg, "base")


# ------------------------------------------------------------------ floor maps


def _write_png(path: Path, w: int, h: int) -> None:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    raw = b"".join(b"\x00" + b"\x80\x80\x80" * w for _ in range(h))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_camera_maps(tmp_path: Path) -> None:
    import json

    _write_png(tmp_path / "map.png", 40, 20)
    (tmp_path / "cal.json").write_text(
        json.dumps(
            {
                "sensors": [
                    {
                        "id": "cam1",
                        "scaleFactor": 10.0,
                        "translationToGlobalCoordinates": {"x": 2, "y": 1},
                        # 3 m up at (1, 2), looking along +y; picture x = world x
                        "extrinsicMatrix": [[1, 0, 0, -1], [0, 0, -1, 3], [0, 1, 0, -2]],
                        "intrinsicMatrix": [[540, 0, 960], [0, 540, 540], [0, 0, 1]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "clip.mp4").write_bytes(bytes(range(100)))
    risk = tmp_path / "risk.yaml"
    risk.write_text("zones:\n  - name: lane\n    polygon: [[0, 0], [1, 0], [1, 1]]\n", "utf-8")
    cfg = CFG | {
        "cameras": {
            "cam1": {
                "calibration": "cal.json",
                "floor_map": "map.png",
                "risk_config": str(risk),
                "view_bounds_m": [-2, 2, -1, 1],
                "expected": "No alert",
                "video": "clip.mp4",
            },
            "cam2": {"calibration": "missing.json", "floor_map": "missing.png"},
        }
    }
    settings = Settings(
        _env_file=None,
        event_bus="memory",
        data_dir=tmp_path,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/t.db",
    )
    with TestClient(create_app(settings, cfg, InMemoryBus())) as client:
        cams = {c["camera_id"]: c for c in client.get("/cameras").json()}
        c1 = cams["cam1"]
        assert c1["expected"] == "No alert" and cams["cam2"]["expected"] is None
        assert c1["has_image"] and (c1["image_width_px"], c1["image_height_px"]) == (40, 20)
        assert c1["scale_px_per_m"] == 10.0 and c1["offset_m"] == [2.0, 1.0]
        assert c1["zones"] == [{"name": "lane", "polygon_m": [[0, 0], [1, 0], [1, 1]]}]
        assert cams["cam2"]["has_image"] is False
        img = client.get("/cameras/cam1/map.png")
        assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
        assert client.get("/cameras/cam2/map.png").status_code == 404
        pose = c1["pose"]
        assert pose["position_m"] == [1, 2, 3] and pose["forward"] == [0, 1, 0]
        assert pose["vertical_fov_deg"] == pytest.approx(90)
        assert c1["has_video"] and not cams["cam2"]["has_video"] and cams["cam2"]["pose"] is None
        part = client.get("/cameras/cam1/video", headers={"Range": "bytes=10-19"})  # seeking
        assert part.status_code == 206 and part.content == bytes(range(10, 20))
        assert client.get("/cameras/cam2/video").status_code == 404
