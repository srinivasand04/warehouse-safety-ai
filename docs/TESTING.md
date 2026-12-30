# How to test

Run everything from the project folder. Commands use `scripts/demo.ps1`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 up
```

| Command | What it does | Time |
|---|---|---|
| `up` | Record the scenarios for the Play button, then start everything | ~2 min |
| `sim <scenario>` | Play one scenario from the terminal | ~20 s |
| `simall` | Play all 10, one after another | ~4 min |
| `check` | Run all 10 without the screen, PASS / FAIL | ~10 s |
| `camera` | Play the real camera clip | ~30 s |
| `test` | All automated tests | ~1 min |
| `staged` | Build the near-miss video and run the detector on it (needs the clip, the v4 weights and ffmpeg); then `up` | ~2 min |
| `telegram` | Find your Telegram chat id ([setup](ALERTS.md)) | ~1 min |
| `summary` | Send the summary of the last 24 hours now | ~5 s |
| `down` | Stop everything (data is kept) | ~10 s |

## 1. Scenarios (dashboard)

1. Open <http://localhost:8088>.
2. Choose a scenario in the "Camera" list, for example "Near miss (simulated)".
3. Press the green **Play** button. The blue line above the map says what should happen.

Starting another one stops the running one. You can also start them from the terminal with `sim`; the
page then switches by itself, unless you picked a camera by hand (reload the page).

| # | Scenario | What happens | Expected |
|---|---|---|---|
| S1 | `near_miss` | Worker steps in front of a forklift, which brakes hard | Red **forecast** alert, about 1 s later a warning that turns critical |
| S2 | `two_people` | Forklift passes 1.5 m beside two workers | Critical alert for **both** workers |
| S3 | `close_call` | Forklift slows down and stops 3.7 m away | Forecast alert and a **warning** that stays yellow |
| S4 | `dock_lane` | Worker enters the forbidden lane and leaves | One **warning**, closed after they leave |
| S5 | `dock_lane_forklift` | The same, with a forklift driving in the lane | One **critical** dock-lane alert |
| S6 | `safe_pass` | Forklift drives by, everybody 6 m away | **No alert** |
| S7 | `parked_forklift` | Worker walks past a parked forklift | **No alert** |
| S8 | `driver` | The driver sits on a parked forklift, then drives off | **No alert**, the driver is grey |
| S9 | `driver_moving` | The forklift is already moving when the camera first sees it | **No alert**, the driver is grey |
| S10 | `worker_in_path` | Worker stands in front of the forklift and looks "inside" it on camera | **Critical** alert, the worker stays green |

S6 to S9 matter as much as the others: an alarm that rings for nothing gets ignored.

## 2. Dashboard checks (by hand)

| # | Do this | Expected |
|---|---|---|
| U1 | Open the dashboard | Green "Live" at the top right |
| U2 | Play `near_miss` | Figures move, dotted lines show the next 3 s |
| U3 | Click an alert in "Live alerts" | It is highlighted in the feed and in the history |
| U4 | Alert history: Severity = critical | Only critical alerts stay |
| U5 | Choose another camera | Map, counters and history change to that camera |
| U6 | `docker stop safefloor-api-1`, then `docker start safefloor-api-1` | "Live" goes away, then comes back by itself |
| U7 | Open Grafana, <http://localhost:3001> | The alerts you just played are counted |
| U8 | Play `camera` | No alert: no tracked person enters the dock lane and both forklifts are parked |
| U9 | 3D view: drag, wheel, then Overview / Top / Floor level / CCTV | The view turns, zooms and flies to each position |
| U10 | Play `camera`, click CCTV | The 3D view and the camera picture show the same scene, in step |
| U11 | Play `near_miss` with "Auto-zoom to threats" on | The view flies to forklift #1 and person #2; red rings, distance, pop-up |
| U12 | Drag the timeline back, press play, then Live | The run and its alerts replay, then it follows the stream again |
| U13 | Click a figure, then Follow | Speed, position and alert are shown; the view moves along |
| U14 | Notify me: Sound, Desktop pop-up; play `near_miss` | A beep and a system notification for critical alerts |
| U15 | Choose a scenario, press Play; press Play on another one halfway | It starts within a few seconds; the first one stops and its alerts are closed |
| U16 | Play "Near miss" | Red frame "Floor siren ON"; "Who was told" shows the supervisor and a countdown |
| U17 | Press "I'm on it" on the phone or the dashboard | Both show who answered; the manager gets nothing |
| U18 | Play it again and wait 2 minutes | The manager is told, once |
| U19 | Camera "Near miss (video, staged)", Play | The video fills the page; red "Collision in 1.6 s" counts down before the forklift brakes, then green "Warned 1.6 s ahead" |
| U21 | `demo.ps1 live`, then camera "Live camera" | The video plays with boxes, red countdown at the near miss; it repeats |
| U22 | Stop it with Ctrl+C | After 5 s: "Camera lost. Nobody is being watched." |
| U23 | Set `DASHBOARD_PASSWORD` in `.env`, run `demo.ps1 up` | The dashboard asks for the password; "Log out" is at the top right |
| U20 | Press "✓ Check the app", then "Start the check" (about 3 minutes) | All 12 scenarios are played one after the other, each says PASS; the end says "Everything works" |

U17 (phone) and U18 need Telegram, see [ALERTS.md](ALERTS.md).

## 3. Automated tests

| Area | File | Checks |
|---|---|---|
| Scenarios | `tests/test_scenarios.py` | S1 to S10 raise exactly the expected alerts, and that the check can fail |
| Risk rules | `tests/test_risk.py` | Time to collision, distances, zones, driver filter |
| Occlusion | `tests/test_occlusion.py` | A half-hidden parked forklift does not "move" |
| Forecast | `tests/test_forecast*.py` | Model, baseline, early warning |
| API | `tests/test_{api,replay,demo}.py` | Storage, duplicates, filters, WebSocket, replay, Play button |
| Staged video | `tests/test_staged_video.py` | Forklift movement, cut-out, filled floor |
| Alert messages | `tests/test_notify.py` | Supervisor, manager, answers, retries, restart, strangers, secret key, picture, summary |
| Vision | `tests/test_{detect,track,homography,kinematics,relabel,smartspaces}*.py` | Dataset, tracking, pixels to meters |
| Dashboard | `web/src/**/*.test.ts*` | Map, feed, history, counters, live updates, timeline, pop-ups, camera picture, 3D coordinates |

GitHub runs all of them on every pull request.

## Known gaps

- Camera_0025 sees only a corner of the dock lane. One person standing there at the edge of the picture
  (0 to 6 s) is not tracked, so there is no alert.
- The 3D drawing itself has no automated test (the test browser has no graphics card): use U9 to U13.
- The scenarios are simulated positions. They test the rules, forecast, streaming and dashboard, not
  the camera detector.
- The driver is recognised by moving together with the forklift. A worker walking right in front of a
  forklift, in the same direction and at nearly its speed, can be mistaken for the driver.
