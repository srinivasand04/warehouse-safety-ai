"""What the messages say."""

from __future__ import annotations

from datetime import datetime
from statistics import median

from api.db import IncidentRow
from notify.store import aware

SIMULATED = ("Sim_", "Staged_")  # camera names of tests


def is_test(i: IncidentRow) -> bool:
    """Simulated, or a video played as a camera (run "test-..."): nobody is in danger."""
    return i.camera_id.startswith(SIMULATED) or i.run_id.startswith("test-")


def what(i: IncidentRow) -> str:
    if i.kind == "zone":
        return f"Person #{i.track_ids[-1]} is in {(i.zone or 'a danger zone').replace('_', ' ')}"
    pair = f"Forklift #{i.track_ids[0]} and person #{i.track_ids[-1]}"
    return f"{pair}: collision {'predicted' if i.source == 'forecast' else 'danger'}"


def _wait(seconds: float) -> str:
    s = round(seconds)
    return f"{s} s" if s < 90 else f"{round(s / 60)} min"


def _where(i: IncidentRow) -> str:
    at = ""
    if i.location_x_m is not None and i.location_y_m is not None:
        at = f" (x {i.location_x_m:.1f} m, y {i.location_y_m:.1f} m)"
    return f"Camera: {i.camera_id}{at}"


def alert_text(i: IncidentRow, escalate_after_s: float, to_manager: bool = False) -> str:
    lines = []
    if is_test(i):
        lines.append("🧪 TEST, simulated. Nobody is in danger.")
    if to_manager:
        lines.append(f"⚠️ Nobody answered for {_wait(escalate_after_s)}.")
    lines += [f"🔴 {what(i)}", _where(i)]
    if i.min_ttc_s is not None:
        lines.append(f"Time to collision: {i.min_ttc_s:.1f} s")
    if not to_manager:
        lines.append(f"No answer within {_wait(escalate_after_s)}: the manager is told.")
    return "\n".join(lines)


def answered_text(text: str, i: IncidentRow) -> str:
    assert i.acked_at is not None
    took = (aware(i.acked_at) - aware(i.created_at)).total_seconds()
    return f"{text}\n\n✅ {i.acked_by} is on it (after {_wait(took)})."


def summary_text(rows: list[IncidentRow], since: datetime, until: datetime) -> str:
    """Counts of real incidents; simulated ones are only mentioned."""
    real = [r for r in rows if not is_test(r)]
    tests = len(rows) - len(real)
    lines = [f"📋 Safety summary, {since:%d %b %H:%M} to {until:%d %b %H:%M}"]
    if real:
        acked = [r for r in real if r.acked_at is not None]
        times = [(aware(r.acked_at) - aware(r.created_at)).total_seconds() for r in acked]
        lines.append(f"Critical incidents: {len(real)}")
        lines.append(f"Answered: {len(acked)} of {len(real)}")
        if times:
            lines.append(f"Typical time to answer: {_wait(median(times))}")
        lines.append(
            f"Passed on to the manager: {sum(r.manager_sent_at is not None for r in real)}"
        )
        cameras = [r.camera_id for r in real]
        worst = max(sorted(set(cameras)), key=cameras.count)
        lines.append(f"Most at: {worst} ({cameras.count(worst)})")
    else:
        lines.append("No critical incidents.")
    if tests:
        lines.append(f"Not counted: {tests} simulated test(s).")
    return "\n".join(lines)
