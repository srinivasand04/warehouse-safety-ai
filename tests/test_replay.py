from __future__ import annotations

import asyncio
import csv
import json
import math
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from api.bus import InMemoryBus
from api.events import AlertMessage, TrackFrame, TrackPoint, dump_event, parse_event
from api.replay import (
    build_engine,
    compare_with_saved,
    iter_run,
    load_tracks,
    main,
    replay,
)

TOPICS = {"alerts": "t.alerts", "tracks": "t.tracks"}
FIELDS = [
    "frame",
    "t",
    "track_id",
    "cls",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "u",
    "v",
    "x_m",
    "y_m",
    "vx",
    "vy",
    "speed",
    "heading_deg",
]


def _alert(**kw) -> AlertMessage:
    base = dict(
        camera_id="cam",
        run_id="r1",
        t=1.0,
        frame=10,
        event="opened",
        alert_id="cam:r1:1",
        seq=1,
        kind="collision",
        severity="WARNING",
        track_ids=[1, 2],
        start_t=0.7,
        end_t=1.0,
    )
    return AlertMessage(**(base | kw))


@pytest.fixture
def approach_csv(tmp_path: Path) -> Path:
    """Forklift #1 drives at 2 m/s straight at standing person #2 (3 s at 10 fps)."""
    path = tmp_path / "cam_a" / "tracks.csv"
    path.parent.mkdir()
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i in range(31):
            t = i / 10
            x = -8.0 + 2.0 * t
            w.writerow(
                [i, t, 1, "forklift", 0.9, 0, 0, 100, 100, 50, 100, x, 0.0, 2.0, 0.0, 2.0, 0.0]
            )
            w.writerow(
                [i, t, 2, "person", 0.9, 500, 0, 540, 120, 520, 120, 0.0, 0.0, 0.0, 0.0, 0.0, "nan"]
            )
    return path


# ------------------------------------------------------------------ events


def test_events_round_trip_and_pick_type_by_discriminator() -> None:
    frame = TrackFrame(
        camera_id="cam",
        run_id="r1",
        t=0.5,
        frame=5,
        objects=[TrackPoint(track_id=1, cls="person", x_m=1, y_m=2)],
    )
    alert = _alert()
    for ev in (frame, alert):
        back = parse_event(dump_event(ev))
        assert type(back) is type(ev)
        assert back == ev


def test_track_point_turns_nan_into_null() -> None:
    p = TrackPoint(track_id=1, cls="person", x_m=0, y_m=0, heading_deg=math.nan, speed=math.inf)
    assert p.heading_deg is None and p.speed is None
    assert "NaN" not in p.model_dump_json()


def test_alert_validation_rules() -> None:
    with pytest.raises(ValidationError, match="horizon_s"):
        _alert(source="forecast")
    with pytest.raises(ValidationError, match="forecast alerts only"):
        _alert(horizon_s=2.0)
    with pytest.raises(ValidationError, match="end_t"):
        _alert(end_t=0.1)
    with pytest.raises(ValidationError):
        _alert(severity="LOW")
    predicted = _alert(source="forecast", horizon_s=3.0, confidence=0.8)
    assert predicted.horizon_s == 3.0


def test_alert_id_format() -> None:
    assert AlertMessage.make_id("Camera_0025", "replay-1", 7) == "Camera_0025:replay-1:7"


# ------------------------------------------------------------------ replay


def test_load_tracks_groups_by_frame(approach_csv: Path) -> None:
    by_frame = load_tracks(approach_csv)
    assert list(by_frame)[:3] == [0, 1, 2] and len(by_frame) == 31
    assert {r.cls for r in by_frame[0]} == {"forklift", "person"}
    assert math.isnan(by_frame[0][1].heading_deg)


def test_load_tracks_rejects_missing_columns(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("frame,t\n0,0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_tracks(bad)


def test_iter_run_emits_alert_lifecycle(approach_csv: Path) -> None:
    engine, manager = build_engine({})
    batches = list(iter_run(load_tracks(approach_csv), engine, manager, "cam_a", "r1"))
    events = [e for _, evs in batches for e in evs]
    frames = [e for e in events if isinstance(e, TrackFrame)]
    alerts = [e for e in events if isinstance(e, AlertMessage)]

    assert len(frames) == 31
    assert [a.event for a in alerts] == ["opened", "escalated", "closed"]
    opened, escalated, closed = alerts
    assert opened.severity == "WARNING" and escalated.severity == "CRITICAL"
    assert closed.severity == "CRITICAL"
    assert {a.alert_id for a in alerts} == {"cam_a:r1:1"}
    assert opened.track_ids == [1, 2] and opened.kind == "collision"
    assert opened.location_m == (0.0, 0.0)  # the person, not the forklift
    assert closed.end_t >= escalated.t > opened.t
    times = [t for t, _ in batches]
    assert times == sorted(times)


def test_replay_paces_by_video_time_and_routes_topics() -> None:
    bus, slept, now = InMemoryBus(), [], [100.0]

    async def fake_sleep(d: float) -> None:
        slept.append(round(d, 6))
        now[0] += d

    def batch(t: float) -> tuple[float, list]:
        tf = TrackFrame(camera_id="c", run_id="r", t=t, frame=int(t * 10), objects=[])
        return t, [tf, _alert(t=t, end_t=max(t, 0.7))] if t == 1.0 else [tf]

    stats = asyncio.run(
        replay(
            [batch(0.0), batch(1.0), batch(2.0)],
            bus,
            TOPICS,
            speed=2.0,
            sleep=fake_sleep,
            clock=lambda: now[0],
        )
    )
    assert slept == [0.5, 0.5]  # 1 s of video at 2x = 0.5 s wall
    assert [topic for topic, _ in bus.published] == ["t.tracks", "t.tracks", "t.alerts", "t.tracks"]
    assert stats.track_frames == 3 and stats.alert_events["opened"] == 1


def test_replay_can_skip_tracks_and_not_wait() -> None:
    bus = InMemoryBus()
    tf = TrackFrame(camera_id="c", run_id="r", t=5.0, frame=50, objects=[])

    async def no_sleep(d: float) -> None:
        raise AssertionError("speed 0 must not sleep")

    asyncio.run(
        replay(
            [(0.0, [tf]), (5.0, [tf, _alert()])],
            bus,
            TOPICS,
            speed=0,
            publish_tracks=False,
            sleep=no_sleep,
        )
    )
    assert [topic for topic, _ in bus.published] == ["t.alerts"]


def test_in_memory_bus_fans_out_to_subscribers() -> None:
    async def go() -> list:
        bus = InMemoryBus()
        q1, q2 = bus.subscribe("t.alerts"), bus.subscribe("t.alerts")
        await bus.publish("t.alerts", _alert())
        return [q1.get_nowait(), q2.get_nowait()]

    a, b = asyncio.run(go())
    assert a == b and a.alert_id == "cam:r1:1"


def test_compare_with_saved() -> None:
    alerts = {"x": _alert(event="closed", severity="CRITICAL")}
    saved = [
        {"id": 1, "kind": "collision", "severity": "CRITICAL", "track_ids": [1, 2], "zone": None}
    ]
    assert compare_with_saved(alerts, saved) == []
    saved[0]["severity"] = "WARNING"
    assert compare_with_saved(alerts, saved) == [
        "alert #1 severity: replay 'CRITICAL' vs saved 'WARNING'"
    ]
    assert "alert count" in compare_with_saved({}, saved)[0]


def test_cli_dry_run(approach_csv: Path, tmp_path: Path) -> None:
    risk_cfg = tmp_path / "risk.yaml"
    risk_cfg.write_text("engine: {}\nalerts: {}\nzones: []\n", encoding="utf-8")
    saved_dir = tmp_path / "saved"
    (saved_dir / "cam_a").mkdir(parents=True)
    (saved_dir / "cam_a" / "alerts.json").write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "kind": "collision",
                    "severity": "CRITICAL",
                    "track_ids": [1, 2],
                    "zone": None,
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "stream.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "kafka": {"client_id": "test", "topics": TOPICS},
                "replay": {
                    "tracks_csv": str(approach_csv),
                    "risk_config": str(risk_cfg),
                    "saved_alerts_dir": str(saved_dir),
                    "speed": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    assert main(["--config", str(cfg), "--dry-run"]) == 0
    assert main(["--config", str(cfg), "--dry-run", "--tracks", str(tmp_path / "nope.csv")]) == 1
