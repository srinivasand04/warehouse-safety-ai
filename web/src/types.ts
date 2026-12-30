// Mirrors api/events.py and api/schemas.py (the Python side is the source of truth).

export type Severity = "WARNING" | "CRITICAL";
export type AlertStatus = "open" | "closed";
export type LifecycleEvent = "opened" | "escalated" | "closed";

export interface TrackPoint {
  track_id: number;
  cls: string;
  x_m: number;
  y_m: number;
  vx: number | null;
  vy: number | null;
  speed: number | null;
  heading_deg: number | null;
  operator: boolean;
  future?: [number, number][] | null; // forecast path, 0.2 s per point
  box?: [number, number, number, number] | null; // x1, y1, x2, y2 in camera pixels
}

export interface TrackFrame {
  type: "tracks";
  camera_id: string;
  run_id: string;
  emitted_at: string;
  t: number;
  frame: number;
  objects: TrackPoint[];
}

export interface AlertEvent {
  type: "alert";
  event: LifecycleEvent;
  event_id: string;
  alert_id: string;
  camera_id: string;
  t: number;
  severity: Severity;
  emitted_at: string;
}

export interface Alert {
  alert_id: string;
  camera_id: string;
  run_id: string;
  seq: number;
  source: "rule" | "forecast";
  kind: "collision" | "zone";
  severity: Severity;
  status: AlertStatus;
  track_ids: number[];
  zone: string | null;
  start_t: number;
  end_t: number;
  duration_s: number;
  min_ttc_s: number | null;
  min_distance_m: number | null;
  reasons: string[];
  location_m: [number, number] | null;
  horizon_s: number | null;
  confidence: number | null;
  opened_at: string;
  updated_at: string;
  closed_at: string | null;
}

export interface AlertPage {
  items: Alert[];
  total: number;
  limit: number;
  offset: number;
}

export interface Stats {
  total: number;
  open: number;
  by_severity: Record<string, number>;
  by_kind: Record<string, number>;
  by_source: Record<string, number>;
  by_status: Record<string, number>;
}

export interface Zone {
  name: string;
  polygon_m: [number, number][];
}

export interface CameraPose {
  position_m: [number, number, number]; // x, y, height
  forward: [number, number, number]; // unit viewing direction, z up
  vertical_fov_deg: number;
  frame_width_px: number;
  frame_height_px: number;
}

/** One alert a recording must raise; severity null = either one is fine. */
export interface ExpectedAlert {
  source: "rule" | "forecast";
  kind: "collision" | "zone";
  severity: Severity | null;
  track_ids: number[];
}

export interface Session {
  login_required: boolean;
  logged_in: boolean;
}

export interface Health {
  status: string;
  database: boolean;
  consumer: string;
}

export interface CameraMap {
  camera_id: string;
  has_image: boolean;
  image_width_px: number | null;
  image_height_px: number | null;
  scale_px_per_m: number | null;
  offset_m: [number, number] | null;
  view_bounds_m: [number, number, number, number] | null; // x_min, x_max, y_min, y_max
  zones: Zone[];
  expected?: string | null; // test scenarios: what the viewer should see
  expected_alerts?: ExpectedAlert[] | null; // exactly these; null = not checked
  pose?: CameraPose | null;
  live?: boolean; // a real camera: pictures arrive one by one
  has_video?: boolean;
  can_play?: boolean; // a recording can be started from the page
}

export interface Incident {
  id: number;
  alert_id: string;
  camera_id: string;
  run_id: string;
  kind: "collision" | "zone";
  track_ids: number[];
  zone: string | null;
  created_at: string;
  channel: string; // "telegram", or "log" while Telegram is not set up
  supervisor_sent_at: string | null;
  manager_sent_at: string | null;
  error: string | null;
  acked_at: string | null;
  acked_by: string | null;
  escalate_at: string;
}

export interface DemoRun {
  camera_id: string;
  run_id: string;
  duration_s: number;
}

// WebSocket server -> client
export interface SnapshotMessage {
  type: "snapshot";
  frames: TrackFrame[];
  open_alerts: Alert[];
}

export interface AlertUpdateMessage {
  type: "alert_update";
  event: AlertEvent;
  alert: Alert;
}

export type LiveMessage = SnapshotMessage | TrackFrame | AlertUpdateMessage;
