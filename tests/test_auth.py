"""The login: nothing is reachable without it, and it is off when no password is set."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api.auth import SESSION_S, Auth, TooManyAttempts
from api.main import create_app
from api.pictures import MAX_BYTES, PictureStore
from core.config import Settings

SECRET = "test-only-password"
DASHBOARD = "http://localhost:8088"
JPEG = b"\xff\xd8picture"
CFG = {
    "kafka": {"client_id": "t", "topics": {"alerts": "t.a", "tracks": "t.t"}},
    "api": {"cors_origins": [DASHBOARD]},
    "cameras": {"cam": {"live": True}, "clip": {}},
}


def _client(tmp_path: Path, password: str) -> TestClient:
    settings = Settings(
        _env_file=None,
        event_bus="memory",
        data_dir=tmp_path,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/t.db",
        dashboard_password=password,
    )
    return TestClient(create_app(settings, CFG))


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with _client(tmp_path, SECRET) as c:
        yield c


@pytest.fixture
def open_client(tmp_path: Path) -> Iterator[TestClient]:
    with _client(tmp_path, "") as c:
        yield c


def test_everything_is_closed_until_login(client: TestClient) -> None:
    for path in ("/alerts", "/cameras", "/stats", "/incidents", "/docs", "/openapi.json", "/nope"):
        r = client.get(path, headers={"Origin": DASHBOARD})
        assert r.status_code == 401, path
        assert r.headers["access-control-allow-origin"] == DASHBOARD  # the page can read the 401
    assert client.put("/cameras/cam/pictures/r/1", content=JPEG).status_code == 401
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/live"):
        pass
    assert client.get("/health").status_code == 200  # Docker needs it
    assert client.get("/session").json() == {"login_required": True, "logged_in": False}

    assert client.post("/login", json={"password": "wrong"}).status_code == 401
    r = client.post("/login", json={"password": SECRET})
    assert r.status_code == 204
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and SECRET not in cookie

    assert client.get("/alerts").status_code == 200
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "snapshot"
    client.post("/logout")
    assert client.get("/alerts").status_code == 401


def test_another_site_cannot_use_the_session(client: TestClient) -> None:
    client.post("/login", json={"password": SECRET})
    evil = {"Origin": "http://evil.example"}
    assert client.post("/cameras/clip/play", headers=evil).status_code == 403
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/live", headers=evil):
        pass


def test_no_password_means_no_login(open_client: TestClient) -> None:
    assert open_client.get("/session").json() == {"login_required": False, "logged_in": True}
    assert open_client.get("/alerts").status_code == 200


def test_sessions_expire_and_cannot_be_forged() -> None:
    now = 1000.0
    auth = Auth(SECRET, clock=lambda: now)
    token = auth.login(SECRET)
    assert auth.valid(token)
    assert not auth.valid(None) and not auth.valid("") and not auth.valid("9999999999.")
    assert not auth.valid("9999999999." + token.split(".")[1])  # a later expiry, old signature
    assert not auth.valid("é.é")
    assert not Auth("another", clock=lambda: now).valid(token)  # new password: all logged out
    now += SESSION_S
    assert not auth.valid(token)


def test_guessing_is_slowed_down() -> None:
    now = 0.0
    auth = Auth(SECRET, clock=lambda: now)
    for _ in range(5):
        assert auth.login("guess") is None
    with pytest.raises(TooManyAttempts):
        auth.login(SECRET)
    now += 61
    assert auth.login(SECRET)


def test_pictures(open_client: TestClient) -> None:
    c = open_client
    assert c.put("/cameras/cam/pictures/r/1", content=JPEG).status_code == 204
    r = c.get("/cameras/cam/pictures/r/1")
    assert (r.content, r.headers["content-type"]) == (JPEG, "image/jpeg")
    assert c.get("/cameras/cam/pictures/r/2").status_code == 404
    assert c.put("/cameras/clip/pictures/r/1", content=JPEG).status_code == 404  # not live
    assert c.put("/cameras/cam/pictures/r/1", content=b"<html>").status_code == 422
    assert c.put("/cameras/cam/pictures/r/1", content=JPEG + b"x" * MAX_BYTES).status_code == 413
    cams = {x["camera_id"]: x["live"] for x in c.get("/cameras").json()}
    assert cams == {"cam": True, "clip": False}


def test_only_the_newest_pictures_are_kept() -> None:
    store = PictureStore(keep=2)
    for i in range(3):
        store.put("cam", "r", i, JPEG)
    assert [store.get("cam", "r", i) is not None for i in range(3)] == [False, True, True]
