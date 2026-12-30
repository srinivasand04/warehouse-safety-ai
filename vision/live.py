"""Watch a camera live: picture -> detect -> track -> rules + forecast -> Kafka -> dashboard.

    python -m vision.live                     # CAMERA_URL in .env, else the demo clip as a camera
    python -m vision.live --source clip.mp4   # any video, played as if it were a camera
    python -m vision.live --snapshot          # one picture with a pixel grid, to set up a camera

The camera's floor points, zones and floor plan are in configs/stream.yaml, cameras.Live_Camera.
Only the newest picture is used, so a slow PC checks fewer pictures per second but stays live.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from api.bus import AnyEvent, EventBus, KafkaBus
from api.events import TrackFrame
from api.replay import EventBuilder, build_engine
from core.config import PROJECT_ROOT, Settings, get_settings, load_yaml
from core.logging import setup_logging
from core.power import use_full_speed
from vision.geometry.homography import GroundPlane
from vision.io.live import CameraLost, LiveCamera
from vision.io.video import Frame, VideoReader, is_stream, safe_name
from vision.track.pipeline import TrackingPipeline

logger = logging.getLogger("live")

MIN_FPS = 5.0  # measured on the staged clip: at about 4 the near miss got no early warning
RETRY_S = (1, 2, 5, 10, 30)


class SetupError(Exception):
    """The camera is not set up; the text says what to do."""


@dataclass(frozen=True)
class Source:
    path: str
    is_test: bool  # a file, not a camera: messages are marked as a test


def pick_source(arg: str | None, camera: Mapping[str, Any], settings: Settings) -> Source:
    raw = arg or settings.camera_url.get_secret_value() or camera["source"]
    if is_stream(raw):
        return Source(raw, is_test=False)
    path = Path(raw)
    if not path.is_absolute():
        path = next((p for p in (Path.cwd() / path, settings.data_path / path) if p.exists()), path)
    if not path.is_file():
        raise SetupError(f"Video not found: {raw}")
    return Source(str(path), is_test=True)


def ground_plane(
    camera: Mapping[str, Any],
    source: Source,
    cameras: Mapping[str, Mapping[str, Any]],
    data_root: Path,
) -> GroundPlane:
    """Pixels -> meters for this camera. Refuses to borrow another camera's calibration."""
    if points := camera.get("floor_points"):
        if len(points) < 4:
            raise SetupError("floor_points needs at least 4 points")
        return GroundPlane.from_correspondences(
            [p["pixel"] for p in points], [p["meters"] for p in points]
        )
    same_view = [
        (data_root / c["video"]).resolve()
        for name, c in cameras.items()
        if c.get("video")
        and c.get("calibration") == camera["calibration"]
        and c.get("sensor_id", name) == camera["sensor_id"]
    ]
    if is_stream(source.path) or Path(source.path).resolve() not in same_view:
        raise SetupError(
            "This camera has no floor points yet, so distances would be wrong. "
            "Run with --snapshot, then fill in floor_points (docs/LIVE_CAMERA.md)."
        )
    return GroundPlane.from_nvidia_calibration(
        data_root / camera["calibration"], camera["sensor_id"]
    )


def pixel_grid(image: np.ndarray, step: int = 100) -> np.ndarray:
    """The picture with numbered lines, to read off the pixel position of floor points."""
    out = image.copy()
    h, w = out.shape[:2]
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.putText(out, str(x), (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    for y in range(step, h, step):
        cv2.line(out, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(out, str(y), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return out


class PictureSender:
    """Sends pictures to the API. Best effort: alerts must not depend on the picture."""

    def __init__(self, client: httpx.AsyncClient, password: str = "") -> None:
        self._client, self._password = client, password
        self._failing = False

    async def send(self, camera_id: str, run_id: str, frame: int, jpeg: bytes) -> bool:
        url = f"/cameras/{camera_id}/pictures/{run_id}/{frame}"
        try:
            r = await self._client.put(url, content=jpeg)
            if r.status_code == 401 and self._password:
                await self._client.post("/login", json={"password": self._password})
                r = await self._client.put(url, content=jpeg)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            if not self._failing:
                logger.warning("The dashboard gets no pictures (alerts still work): %s", exc)
            self._failing = True
            return False
        if self._failing:
            logger.info("The dashboard gets pictures again")
        self._failing = False
        return True


class SpeedMeter:
    """Pictures checked per second over the last 10 s; warns when that is too few."""

    def __init__(self, window_s: float = 10.0) -> None:
        self._window_s = window_s
        self._times: deque[float] = deque()
        self._next_report = window_s

    def add(self, t: float) -> float | None:
        """The speed, once per window; else None."""
        self._times.append(t)
        while t - self._times[0] > self._window_s:
            self._times.popleft()
        if t < self._next_report:
            return None
        self._next_report = t + self._window_s
        return (len(self._times) - 1) / max(t - self._times[0], 1e-6)


async def watch(
    camera: LiveCamera,
    pipeline: TrackingPipeline,
    builder: EventBuilder,
    bus: EventBus,
    topics: Mapping[str, str],
    pictures: PictureSender,
    jpeg_quality: int = 75,
    lost_after_s: float = 5.0,
) -> int:
    """One connection, until the camera is lost. Returns the number of pictures checked."""
    n, last_t, last_frame = 0, 0.0, 0
    meter = SpeedMeter()

    async def publish(events: list[AnyEvent]) -> None:
        for ev in events:
            if not isinstance(ev, TrackFrame):
                await bus.publish(topics["alerts"], ev)
                logger.info("%s %s %s: %s", ev.event, ev.severity, ev.kind, "; ".join(ev.reasons))

    async def show(frame: Frame, events: list[AnyEvent]) -> None:
        """Picture first, then its positions: the dashboard asks for the picture of a position."""
        quality = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        ok, jpeg = await asyncio.to_thread(cv2.imencode, ".jpg", frame.image, quality)
        if ok:
            await pictures.send(builder.camera_id, builder.run_id, frame.index, jpeg.tobytes())
        for ev in events:
            if isinstance(ev, TrackFrame):
                await bus.publish(topics["tracks"], ev)

    showing: asyncio.Task[None] | None = None  # runs next to the detection of the next picture
    try:
        while True:
            try:
                frame = await asyncio.to_thread(camera.next, lost_after_s)
            except CameraLost as exc:
                logger.warning("Camera lost: %s", exc)
                return n
            _, records = await asyncio.to_thread(pipeline.process, frame)
            last_t, last_frame = frame.timestamp_s, frame.index
            events = builder.step(last_t, last_frame, records, always=True)
            await publish(events)  # warnings first, pictures after
            if showing is not None:
                await showing  # keeps the order, and at most one picture on its way
            showing = asyncio.create_task(show(frame, events))
            n += 1
            if (fps := meter.add(last_t)) is not None:
                logger.info("%.1f pictures per second, %d objects", fps, len(records))
                if fps < MIN_FPS:
                    logger.warning("Too slow: short dangers can be missed. Use a graphics card")
    finally:
        await publish(builder.close(last_t, last_frame))  # no alert may stay open for ever
        if showing is not None:
            await showing


async def run(args: argparse.Namespace, cfg: dict[str, Any], settings: Settings) -> int:
    from forecast.predictor import build_monitor
    from vision.track.run import build_detector, build_pipeline

    camera_id = args.camera
    cameras = cfg["cameras"]
    cam = cameras.get(camera_id) or {}
    if not cam.get("live"):
        raise SetupError(f"{camera_id} is not a live camera in configs/stream.yaml")
    source = pick_source(args.source, cam, settings)
    lcfg = cfg["live"]

    if args.snapshot:
        with VideoReader(source.path) as reader:
            frame = next(reader.frames(max_frames=1), None)
        if frame is None:
            raise SetupError("The camera sent no picture")
        out = PROJECT_ROOT / "outputs" / "live" / "snapshot.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), pixel_grid(frame.image))
        logger.info("Saved %s", out)
        return 0

    plane = ground_plane(cam, source, cameras, settings.data_path)
    tcfg = load_yaml("configs/track.yaml")
    tcfg["detector"] = {**tcfg["detector"], **lcfg.get("detector", {})}
    try:
        detector = build_detector(tcfg)
    except FileNotFoundError as exc:
        raise SetupError(f"{exc}. Make it with: python -m vision.detect.export") from exc
    detector(np.zeros((720, 1280, 3), np.uint8))  # the first call is slow: not on a live picture
    risk_cfg = load_yaml(cam.get("risk_config", "configs/risk.yaml"))
    forecast_cfg = load_yaml(cfg["replay"].get("forecast_config", "configs/forecast.yaml"))

    topics = cfg["kafka"]["topics"]
    bus = KafkaBus(settings.kafka_bootstrap_servers, "safefloor-live", topics=topics.values())
    await bus.start()
    client = httpx.AsyncClient(base_url=settings.api_url, timeout=2.0)
    pictures = PictureSender(client, settings.dashboard_password.get_secret_value())
    failures = 0
    try:
        while True:
            # A new connection = a new run: track numbers and times start again.
            prefix = "test" if source.is_test else "live"
            run_id = f"{prefix}-{datetime.now(UTC):%Y%m%dT%H%M%S}"
            builder = EventBuilder(
                *build_engine(risk_cfg),
                camera_id,
                run_id,
                build_monitor(forecast_cfg, PROJECT_ROOT),
            )
            pipeline = build_pipeline(
                tcfg, detector, plane, cam.get("view_bounds_m"), float(lcfg["expected_fps"])
            )
            logger.info("Watching %s as %s", safe_name(source.path), camera_id)
            started = time.monotonic()
            with LiveCamera(source.path, lcfg.get("max_fps")) as camera:
                n = await watch(
                    camera, pipeline, builder, bus, topics, pictures, int(lcfg["jpeg_quality"])
                )
            logger.info("%d pictures in %.0f s", n, time.monotonic() - started)
            if source.is_test and (args.once or n == 0):
                return 0 if n else 1
            failures = 0 if n else failures + 1
            wait = RETRY_S[min(failures, len(RETRY_S) - 1)]
            logger.info("Connecting again in %d s", wait)
            await asyncio.sleep(wait)
    finally:
        await client.aclose()
        await bus.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch a camera live")
    parser.add_argument("--source", help="camera address or video (default: CAMERA_URL in .env)")
    parser.add_argument("--camera", default="Live_Camera", help="camera in configs/stream.yaml")
    parser.add_argument("--once", action="store_true", help="play a video once, not in a loop")
    parser.add_argument("--snapshot", action="store_true", help="save one picture with a grid")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per picture otherwise
    use_full_speed()
    try:
        return asyncio.run(run(args, load_yaml("configs/stream.yaml"), settings))
    except SetupError as exc:
        logger.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        logger.info("Stopped")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
