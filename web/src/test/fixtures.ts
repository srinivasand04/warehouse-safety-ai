import type { Alert, AlertUpdateMessage, TrackFrame } from "../types";

export function makeAlert(over: Partial<Alert> = {}): Alert {
  return {
    alert_id: "cam1:r1:1",
    camera_id: "cam1",
    run_id: "r1",
    seq: 1,
    source: "rule",
    kind: "collision",
    severity: "WARNING",
    status: "open",
    track_ids: [3, 7],
    zone: null,
    start_t: 1.0,
    end_t: 1.4,
    duration_s: 0.4,
    min_ttc_s: 1.5,
    min_distance_m: 2.4,
    reasons: ["TTC < 2s"],
    location_m: [1, 2],
    horizon_s: null,
    confidence: null,
    opened_at: "2026-12-21T10:00:00Z",
    updated_at: "2026-12-21T10:00:00Z",
    closed_at: null,
    ...over,
  };
}

export function makeUpdate(
  event: AlertUpdateMessage["event"]["event"],
  over: Partial<Alert> = {},
  eventId = `${event}-${over.alert_id ?? "cam1:r1:1"}`,
): AlertUpdateMessage {
  const alert = makeAlert({ status: event === "closed" ? "closed" : "open", ...over });
  return {
    type: "alert_update",
    alert,
    event: {
      type: "alert",
      event,
      event_id: eventId,
      alert_id: alert.alert_id,
      camera_id: alert.camera_id,
      t: alert.end_t,
      severity: alert.severity,
      emitted_at: "2026-12-21T10:00:01Z",
    },
  };
}

export function makeFrame(frame = 10, over: Partial<TrackFrame> = {}): TrackFrame {
  return {
    type: "tracks",
    camera_id: "cam1",
    run_id: "r1",
    emitted_at: "2026-12-21T10:00:00Z",
    t: frame / 10,
    frame,
    objects: [
      { track_id: 3, cls: "forklift", x_m: 0, y_m: 0, vx: 1.5, vy: 0, speed: 1.5, heading_deg: 0, operator: false },
      { track_id: 7, cls: "person", x_m: 2, y_m: 1, vx: 0, vy: 0, speed: 0, heading_deg: null, operator: false },
      { track_id: 9, cls: "person", x_m: 0, y_m: 0, vx: null, vy: null, speed: null, heading_deg: null, operator: true },
    ],
    ...over,
  };
}
