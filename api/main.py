"""FastAPI service: consumes alerts/positions, stores alerts, serves REST + WebSocket.

alembic upgrade head        # once, creates the tables in Postgres
python -m api.main          # http://localhost:8000/docs

EVENT_BUS=memory DATABASE_URL=sqlite+aiosqlite:///api.db python -m api.main  # no Docker
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.websockets import WebSocketDisconnect

from api.auth import COOKIE, SESSION_S, Auth, AuthMiddleware, TooManyAttempts, session_token
from api.bus import EventBus, EventSource, InMemoryBus, KafkaBus, KafkaSource
from api.consumer import EventProcessor
from api.db import create_all, make_engine, make_sessionmaker
from api.demo import DemoPlayer
from api.hub import LiveClient, LiveHub
from api.maps import CameraMap, load_camera_maps
from api.pictures import MAX_BYTES, PictureStore
from api.schemas import (
    Acknowledge,
    AlertDetail,
    AlertEventOut,
    AlertOut,
    AlertPage,
    DemoRun,
    Health,
    IncidentOut,
    LoginIn,
    SessionOut,
    SnapshotMessage,
    Stats,
)
from api.store import AlertFilter, AlertStore
from core.config import Settings, get_settings, load_yaml
from core.logging import setup_logging
from notify.config import NotifyConfig
from notify.store import IncidentStore

logger = logging.getLogger("api")
JANITOR_EVERY_S = 5.0

Severity = Literal["WARNING", "CRITICAL"]
Status = Literal["open", "closed"]


def create_app(
    settings: Settings | None = None,
    stream_cfg: dict[str, Any] | None = None,
    bus: InMemoryBus | None = None,
) -> FastAPI:
    """App factory. Tests pass their own settings, config and in-memory bus."""
    settings = settings or get_settings()
    cfg = stream_cfg if stream_cfg is not None else load_yaml("configs/stream.yaml")
    acfg: dict[str, Any] = cfg.get("api", {})
    topics: dict[str, str] = cfg["kafka"]["topics"]

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        url = settings.async_database_url
        engine = make_engine(url)
        if url.startswith("sqlite"):
            await create_all(engine)  # dev/tests; Postgres uses `alembic upgrade head`
        sessions = make_sessionmaker(engine)
        store = AlertStore(sessions)
        app.state.incidents = IncidentStore(sessions)
        app.state.notify = NotifyConfig.from_dict(load_yaml("configs/notify.yaml"))
        hub = LiveHub(queue_size=int(acfg.get("ws_queue_size", 256)))
        processor = EventProcessor(
            store,
            hub,
            max_track_age_s=float(acfg.get("max_track_age_s", 5.0)),
            commit_interval_s=float(acfg.get("commit_interval_s", 1.0)),
        )
        source: EventSource
        demo_bus: EventBus
        if settings.event_bus == "memory":
            app.state.bus = bus or InMemoryBus()
            source = app.state.bus.source(*topics.values())
            demo_bus = app.state.bus
        else:
            source = KafkaSource(
                settings.kafka_bootstrap_servers,
                topics.values(),
                group_id=acfg.get("group_id", "safefloor-api"),
                auto_offset_reset=acfg.get("auto_offset_reset", "latest"),
            )
            demo_bus = KafkaBus(settings.kafka_bootstrap_servers, "safefloor-demo")
        app.state.store, app.state.hub, app.state.processor = store, hub, processor
        app.state.bus_kind = settings.event_bus
        app.state.maps, app.state.map_images, app.state.videos = load_camera_maps(
            cfg.get("cameras") or {}, settings.data_path
        )
        app.state.demo = DemoPlayer(
            demo_bus, topics, settings.data_path / acfg.get("demo_dir", "processed/demo")
        )
        task = asyncio.create_task(processor.run_forever(source), name="event-consumer")
        live = [cam_id for cam_id, m in app.state.maps.items() if m.live]
        janitor = asyncio.create_task(_close_abandoned(processor, live), name="janitor")
        logger.info(
            "API started (bus=%s, db=%s)", settings.event_bus, engine.url.render_as_string()
        )
        try:
            yield
        finally:
            await app.state.demo.stop()
            for t in (janitor, task):
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await t
            await engine.dispose()

    app = FastAPI(title="Warehouse SafetyAI API", version="0.1.0", lifespan=lifespan)
    origins = list(acfg.get("cors_origins", []))
    auth = app.state.auth = Auth(settings.dashboard_password.get_secret_value())
    app.state.pictures = PictureStore()
    app.add_middleware(AuthMiddleware, auth=auth, origins=origins)
    app.add_middleware(  # added last = runs first, so refusals carry the CORS headers too
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,  # the session cookie
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


router = APIRouter()


def _store(request: Request) -> AlertStore:
    return request.app.state.store


@router.get("/health", response_model=Health)
async def health(request: Request) -> JSONResponse:
    state = request.app.state
    db_ok = await state.store.ping()
    body = Health(
        status="ok" if db_ok and state.processor.state == "running" else "degraded",
        database=db_ok,
        bus=state.bus_kind,
        consumer=state.processor.state,
        events_processed=state.processor.processed,
        ws_clients=len(state.hub.clients),
    )
    return JSONResponse(body.model_dump(), status_code=200 if db_ok else 503)


@router.get("/session", response_model=SessionOut)
async def session(request: Request) -> SessionOut:
    auth: Auth = request.app.state.auth
    token = session_token(request.headers.get("cookie"))
    return SessionOut(login_required=auth.required, logged_in=auth.valid(token))


@router.post("/login", status_code=204)
async def login(request: Request, body: LoginIn, response: Response) -> None:
    try:
        token = request.app.state.auth.login(body.password)
    except TooManyAttempts as exc:
        raise HTTPException(status_code=429, detail="too many attempts, wait a minute") from exc
    if token is None:
        raise HTTPException(status_code=401, detail="wrong password")
    response.set_cookie(
        COOKIE,
        token,
        max_age=SESSION_S,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )


@router.post("/logout", status_code=204)
async def logout(response: Response) -> None:
    response.delete_cookie(COOKIE, httponly=True, samesite="strict")


@router.get("/alerts", response_model=AlertPage)
async def list_alerts(
    request: Request,
    camera_id: str | None = None,
    run_id: str | None = None,
    severity: Severity | None = None,
    status: Status | None = None,
    kind: Literal["collision", "zone"] | None = None,
    source: Literal["rule", "forecast"] | None = None,
    since: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AlertPage:
    flt = AlertFilter(camera_id, run_id, severity, status, kind, source, since)
    rows, total = await _store(request).list_alerts(flt, limit, offset)
    return AlertPage(
        items=[AlertOut.from_row(r) for r in rows], total=total, limit=limit, offset=offset
    )


@router.get("/alerts/{alert_id}", response_model=AlertDetail)
async def get_alert(request: Request, alert_id: str) -> AlertDetail:
    row = await _store(request).get_alert(alert_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"alert {alert_id} not found")
    base = AlertOut.from_row(row)
    return AlertDetail(**base.model_dump(), events=[AlertEventOut.from_row(e) for e in row.events])


@router.get("/stats", response_model=Stats)
async def stats(
    request: Request,
    camera_id: str | None = None,
    run_id: str | None = None,
    since: datetime | None = None,
) -> Stats:
    data = await _store(request).stats(AlertFilter(camera_id, run_id, since=since))
    return Stats.model_validate(data)


@router.get("/incidents", response_model=list[IncidentOut])
async def list_incidents(
    request: Request,
    camera_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[IncidentOut]:
    """Critical alerts that people were told about, newest first."""
    state = request.app.state
    rows = await state.incidents.latest(camera_id, limit)
    return [IncidentOut.from_row(r, state.notify.escalate_after_s) for r in rows]


@router.post("/incidents/{incident_id}/ack", response_model=IncidentOut)
async def acknowledge(request: Request, incident_id: int, body: Acknowledge) -> IncidentOut:
    """The "I'm on it" button of the dashboard. If somebody was first, their name is returned."""
    state = request.app.state
    row, _ = await state.incidents.acknowledge(incident_id, body.by, datetime.now(UTC))
    if row is None:
        raise HTTPException(status_code=404, detail=f"incident {incident_id} not found")
    return IncidentOut.from_row(row, state.notify.escalate_after_s)


@router.get("/cameras", response_model=list[CameraMap])
async def cameras(request: Request) -> list[CameraMap]:
    """Configured cameras with floor-map calibration and danger zones."""
    demo: DemoPlayer = request.app.state.demo
    return [
        m.model_copy(update={"can_play": demo.path(m.camera_id).exists()})
        for m in request.app.state.maps.values()
    ]


@router.post("/cameras/{camera_id}/play", response_model=DemoRun, status_code=202)
async def play_recording(request: Request, camera_id: str) -> DemoRun:
    """Play this camera's recorded run from the start, as if live. Replaces a running one."""
    demo: DemoPlayer = request.app.state.demo
    if camera_id not in request.app.state.maps or not demo.path(camera_id).exists():
        raise HTTPException(status_code=404, detail=f"no recording for {camera_id}")
    try:
        run_id, duration_s = await demo.play(camera_id)
    except Exception as exc:
        logger.exception("Could not play %s", camera_id)
        raise HTTPException(status_code=503, detail="could not start the recording") from exc
    return DemoRun(camera_id=camera_id, run_id=run_id, duration_s=duration_s)


@router.get("/cameras/{camera_id}/map.png", response_class=FileResponse)
async def camera_map_image(request: Request, camera_id: str) -> FileResponse:
    path = request.app.state.map_images.get(camera_id)
    if path is None:
        raise HTTPException(status_code=404, detail=f"no floor map for {camera_id}")
    return FileResponse(
        path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"}
    )


@router.get("/cameras/{camera_id}/video", response_class=FileResponse)
async def camera_video(request: Request, camera_id: str) -> FileResponse:
    """The recorded clip. Supports Range requests, so the browser can seek without a download."""
    path = request.app.state.videos.get(camera_id)
    if path is None:
        raise HTTPException(status_code=404, detail=f"no video for {camera_id}")
    return FileResponse(path, media_type="video/mp4")


@router.put("/cameras/{camera_id}/pictures/{run_id}/{frame}", status_code=204)
async def put_picture(request: Request, camera_id: str, run_id: str, frame: int) -> None:
    """The live camera program sends each checked picture here."""
    cam = request.app.state.maps.get(camera_id)
    if cam is None or not cam.live:
        raise HTTPException(status_code=404, detail=f"{camera_id} is not a live camera")
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="picture too large")
    try:
        request.app.state.pictures.put(camera_id, run_id, frame, body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/cameras/{camera_id}/pictures/{run_id}/{frame}")
async def get_picture(request: Request, camera_id: str, run_id: str, frame: int) -> Response:
    """The picture of exactly this frame, so that the boxes fit."""
    jpeg = request.app.state.pictures.get(camera_id, run_id, frame)
    if jpeg is None:
        raise HTTPException(status_code=404, detail="this picture is no longer kept")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.websocket("/ws/live")
async def live(ws: WebSocket, camera_id: str | None = None) -> None:
    """Push stream: one `snapshot`, then `tracks` and `alert_update` messages as they happen."""
    hub: LiveHub = ws.app.state.hub
    store: AlertStore = ws.app.state.store
    await ws.accept()
    client = hub.connect(camera_id)  # connect before the snapshot, so nothing is missed
    try:
        open_rows, _ = await store.list_alerts(
            AlertFilter(camera_id=camera_id, status="open"), limit=500
        )
        snap = SnapshotMessage(
            frames=hub.snapshot_frames(camera_id),
            open_alerts=[AlertOut.from_row(r) for r in open_rows],
        )
        await ws.send_text(snap.model_dump_json())
        sender = asyncio.create_task(_pump(ws, client))
        receiver = asyncio.create_task(_drain(ws))  # notices the disconnect while idle
        done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            if not t.cancelled() and (exc := t.exception()) and not _is_disconnect(exc):
                logger.warning("WebSocket closed with error: %r", exc)
    except WebSocketDisconnect:
        pass
    finally:
        hub.disconnect(client)


async def _close_abandoned(processor: EventProcessor, cameras: list[str]) -> None:
    while True:
        await asyncio.sleep(JANITOR_EVERY_S)
        if processor.state != "running":
            continue  # no connection to the event stream: nobody knows if the camera is silent
        try:
            await processor.close_abandoned(cameras)
        except Exception:
            logger.exception("Could not close abandoned alerts")


async def _pump(ws: WebSocket, client: LiveClient) -> None:
    while True:
        await ws.send_text(await client.queue.get())


async def _drain(ws: WebSocket) -> None:
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return


def _is_disconnect(exc: BaseException) -> bool:
    return isinstance(exc, WebSocketDisconnect | RuntimeError | ConnectionError)


def main() -> None:
    import uvicorn

    settings = get_settings()
    setup_logging(settings.log_level)
    acfg = load_yaml("configs/stream.yaml").get("api", {})
    uvicorn.run(
        create_app(settings),
        host=acfg.get("host", "0.0.0.0"),
        port=int(acfg.get("port", 8000)),
        log_config=None,  # keep our logging format
    )


if __name__ == "__main__":
    main()
