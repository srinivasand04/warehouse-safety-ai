"""The Play button: a recording is played as a new live run, through the normal event path."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.bus import InMemoryBus
from api.demo import load_recording, save_recording
from api.events import AlertMessage, TrackFrame, TrackPoint
from api.main import create_app
from core.config import Settings

TOPICS = {"alerts": "t.alerts", "tracks": "t.tracks"}
CFG: dict[str, Any] = {
    "kafka": {"client_id": "test", "topics": TOPICS},
    "api": {"demo_dir": "demo"},
    "cameras": {"short": {}, "long": {}, "none": {}},
}


def _frame(camera: str, t: float) -> TrackFrame:
    point = TrackPoint(track_id=1, cls="person", x_m=0.0, y_m=t)
    return TrackFrame(camera_id=camera, run_id="recording", t=t, frame=int(t * 10), objects=[point])


def _alert(camera: str, event: str, t: float) -> AlertMessage:
    return AlertMessage(
        camera_id=camera,
        run_id="recording",
        t=t,
        frame=int(t * 10),
        event=event,
        alert_id=AlertMessage.make_id(camera, "recording", 1),
        seq=1,
        kind="collision",
        severity="WARNING",
        track_ids=[1, 2],
        start_t=0.0,
        end_t=t,
    )


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    folder = tmp_path / "demo"
    save_recording(
        [
            (0.0, [_frame("short", 0.0), _alert("short", "opened", 0.0)]),
            (0.2, [_frame("short", 0.2), _alert("short", "closed", 0.2)]),
        ],
        folder / "short.jsonl",
    )
    save_recording(
        [
            (0.0, [_frame("long", 0.0), _alert("long", "opened", 0.0)]),
            (60.0, [_frame("long", 60.0), _alert("long", "closed", 60.0)]),
        ],
        folder / "long.jsonl",
    )
    settings = Settings(
        _env_file=None,
        event_bus="memory",
        data_dir=tmp_path,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/t.db",
    )
    with TestClient(create_app(settings, CFG, InMemoryBus())) as c:
        yield c


def _wait_for_alerts(client: TestClient, total: int, status: str, **params: Any) -> dict[str, Any]:
    deadline = time.monotonic() + 20
    while True:
        page = client.get("/alerts", params=params).json()
        if page["total"] == total and all(a["status"] == status for a in page["items"]):
            return page
        assert time.monotonic() < deadline, page
        time.sleep(0.02)


def test_recording_becomes_a_new_run_each_time(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    assert save_recording([(0.5, [_frame("a", 0.5), _alert("a", "opened", 0.5)])], path) == 2
    first, second = load_recording(path, "r1"), load_recording(path, "r2")
    assert [t for t, _ in first] == [0.5]
    alert = first[0][1][1]
    assert isinstance(alert, AlertMessage) and alert.alert_id == "a:r1:1" and alert.run_id == "r1"
    assert {e.event_id for e in first[0][1]}.isdisjoint(e.event_id for e in second[0][1])


def test_play_streams_and_stores_the_run(client: TestClient) -> None:
    assert {c["camera_id"]: c["can_play"] for c in client.get("/cameras").json()} == {
        "short": True,
        "long": True,
        "none": False,
    }
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        r = client.post("/cameras/short/play")
        assert r.status_code == 202 and r.json()["duration_s"] == pytest.approx(0.2)
        got = [ws.receive_json() for _ in range(4)]
    assert [m["type"] for m in got].count("tracks") == 2
    assert {m["run_id"] for m in got if m["type"] == "tracks"} == {r.json()["run_id"]}
    _wait_for_alerts(client, 1, "closed", camera_id="short")
    client.post("/cameras/short/play")  # played again: a second alert, not a skipped duplicate
    _wait_for_alerts(client, 2, "closed", camera_id="short")


def test_starting_another_run_closes_the_open_alerts(client: TestClient) -> None:
    client.post("/cameras/long/play")
    _wait_for_alerts(client, 1, "open", camera_id="long")
    client.post("/cameras/short/play")
    _wait_for_alerts(client, 1, "closed", camera_id="long")
    _wait_for_alerts(client, 1, "closed", camera_id="short")


@pytest.mark.parametrize("camera", ["none", "unknown", "..%2Fsecret"])
def test_nothing_to_play(client: TestClient, camera: str) -> None:
    assert client.post(f"/cameras/{camera}/play").status_code == 404


def test_broker_down_is_reported(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail() -> None:
        raise ConnectionError("no broker")

    monkeypatch.setattr(client.app.state.demo._bus, "start", fail)
    assert client.post("/cameras/short/play").status_code == 503
    monkeypatch.undo()
    assert client.post("/cameras/short/play").status_code == 202
