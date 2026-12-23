// Pure reducer for the live WebSocket stream (easy to unit test, no React needed).
import type { Alert, AlertEvent, LiveMessage, TrackFrame } from "./types";

export const FEED_LIMIT = 100;

export interface FeedItem {
  key: string; // event_id
  event: AlertEvent;
  alert: Alert;
  receivedAt: number; // ms epoch, for "x s ago"
}

export type ConnectionStatus = "connecting" | "open" | "closed";

export interface LiveState {
  status: ConnectionStatus;
  frames: Record<string, TrackFrame>; // latest frame per camera
  openAlerts: Record<string, Alert>; // alert_id -> alert
  feed: FeedItem[]; // newest first
  alertVersion: number; // bumps on every alert change (triggers REST refresh)
}

export const initialLiveState: LiveState = {
  status: "connecting",
  frames: {},
  openAlerts: {},
  feed: [],
  alertVersion: 0,
};

export type LiveAction =
  | { type: "status"; status: ConnectionStatus }
  | { type: "message"; msg: LiveMessage; now?: number };

export function liveReducer(state: LiveState, action: LiveAction): LiveState {
  if (action.type === "status") return { ...state, status: action.status };
  const msg = action.msg;
  switch (msg.type) {
    case "snapshot": {
      const frames: Record<string, TrackFrame> = {};
      for (const f of msg.frames) frames[f.camera_id] = f;
      const openAlerts: Record<string, Alert> = {};
      for (const a of msg.open_alerts) openAlerts[a.alert_id] = a;
      return { ...state, frames, openAlerts, alertVersion: state.alertVersion + 1 };
    }
    case "tracks": {
      const prev = state.frames[msg.camera_id];
      if (prev && prev.run_id === msg.run_id && prev.frame > msg.frame) return state; // stale
      return { ...state, frames: { ...state.frames, [msg.camera_id]: msg } };
    }
    case "alert_update": {
      const { alert, event } = msg;
      if (state.feed.some((f) => f.key === event.event_id)) return state; // duplicate
      const openAlerts = { ...state.openAlerts };
      if (alert.status === "open") openAlerts[alert.alert_id] = alert;
      else delete openAlerts[alert.alert_id];
      const item: FeedItem = { key: event.event_id, event, alert, receivedAt: action.now ?? Date.now() };
      return {
        ...state,
        openAlerts,
        feed: [item, ...state.feed].slice(0, FEED_LIMIT),
        alertVersion: state.alertVersion + 1,
      };
    }
    default:
      return state;
  }
}

/** The camera whose newest frame was sent last ("" when nothing is live yet). */
export function latestCamera(frames: Record<string, TrackFrame>): string {
  let best: TrackFrame | null = null;
  for (const f of Object.values(frames)) {
    if (!best || Date.parse(f.emitted_at) > Date.parse(best.emitted_at)) best = f;
  }
  return best?.camera_id ?? "";
}

/** Highest severity among the open alerts that involve each track (for map highlighting). */
export function trackSeverity(openAlerts: Alert[]): Map<number, Alert["severity"]> {
  const out = new Map<number, Alert["severity"]>();
  for (const a of openAlerts) {
    for (const id of a.track_ids) {
      if (out.get(id) !== "CRITICAL") out.set(id, a.severity);
    }
  }
  return out;
}
