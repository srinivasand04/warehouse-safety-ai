# Live camera and login

```
camera -> vision.live (this PC) -> warnings  -> Kafka -> API -> dashboard, Telegram
                                -> pictures  ----------> API (memory only) -> dashboard
```

Only the newest picture is checked. A slow PC checks fewer pictures, but never falls behind.

## Try it without a camera

```powershell
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 up
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 live
```

Open <http://localhost:8088> and choose **Live camera**. The staged clip plays as if it were a camera,
again and again. Its messages are marked as a test. It needs the clip (`demo.ps1 staged`) and the ONNX
detector (`python -m vision.detect.export`).

## Your own camera

1. Put the address in `.env`: `CAMERA_URL=rtsp://user:password@192.168.1.20:554/stream1`.
   A video file works too. The address is never written to a log.
2. `demo.ps1 snapshot` saves `outputs/live/snapshot.jpg`: one picture with numbered lines.
3. Choose at least 4 points on the floor, far apart. Read their pixels from the picture and measure
   their position with a tape, in meters from one corner.
4. In `configs/stream.yaml`, `cameras.Live_Camera`: delete `sensor_id`, `calibration` and `floor_map`,
   add `floor_points`, and set `view_bounds_m` to the floor that the camera sees (x from, to, y from, to).
5. Danger zones: copy `configs/risk.yaml`, change its `zones`, and put the new name in `risk_config`.
6. `demo.ps1 up`, then `demo.ps1 live`.

Without floor points it refuses to start: another camera's points would give wrong distances.

## What the dashboard says when something is wrong

| Text | Meaning |
|------|---------|
| Camera is not running | `demo.ps1 live` was not started |
| Camera lost | No picture for 5 s. It connects again by itself (after 1 to 30 s) |
| Too slow to be safe | Fewer than 5 pictures per second are checked. Close other programs, or use a graphics card |

## Login

Put your own password in `.env` as `DASHBOARD_PASSWORD` and run `demo.ps1 up`. The dashboard and the
whole API then need it. A login lasts 12 hours; a new password logs everybody out; after 5 wrong
passwords it waits a minute. Empty = no login.

- There is one password for everybody, not one account per person.
- Grafana (<http://localhost:3001>) has no login of its own. It shows numbers only, on this PC only.
- The dashboard, API, Grafana and Kafka listen on this PC only. To open it to a network, put it behind HTTPS first.

## Not tested yet

A real CCTV camera. Tested were a video file and a network video stream.
