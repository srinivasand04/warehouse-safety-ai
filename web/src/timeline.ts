// Pause and rewind for the live stream: the browser keeps the last frames of the current run.
import { useCallback, useEffect, useRef, useState } from "react";
import type { FeedItem } from "./liveState";
import type { Alert, TrackFrame } from "./types";

export const MAX_FRAMES = 3000; // ~3 min at 15 frames/s
const TRAIL_S = 4;
const TICK_MS = 50;

const sameRun = (a: TrackFrame, b: TrackFrame) =>
  a.camera_id === b.camera_id && a.run_id === b.run_id;

/** Add a frame; a new run or another camera starts a new recording. */
export function pushFrame(buffer: TrackFrame[], frame: TrackFrame): TrackFrame[] {
  const last = buffer[buffer.length - 1];
  if (!last || !sameRun(last, frame)) return [frame];
  if (frame.t <= last.t) return buffer;
  return [...buffer.slice(-(MAX_FRAMES - 1)), frame];
}

/** Index of the last frame at or before t (0 if t is before the recording). */
export function indexAt(buffer: TrackFrame[], t: number): number {
  let [lo, hi] = [0, buffer.length - 1];
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (buffer[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return Math.max(0, lo);
}

/** The last seconds before frame i, thinned out to ~5 per second. */
export function recentFrames(buffer: TrackFrame[], i: number): TrackFrame[] {
  const out: TrackFrame[] = [];
  const now = buffer[i]?.t ?? 0;
  for (let k = i; k >= 0 && buffer[k].t >= now - TRAIL_S; k--) {
    if (!out.length || out[out.length - 1].t - buffer[k].t >= 0.19) out.push(buffer[k]);
  }
  return out;
}

/** Alerts that were open at time t of a run, rebuilt from the event feed (newest first). */
export function alertsAt(feed: FeedItem[], runId: string, t: number): Alert[] {
  const latest = new Map<string, FeedItem>();
  for (const f of feed) {
    if (f.alert.run_id !== runId || f.event.t > t || latest.has(f.alert.alert_id)) continue;
    latest.set(f.alert.alert_id, f);
  }
  return [...latest.values()]
    .filter((f) => f.event.event !== "closed")
    .map((f) => ({ ...f.alert, severity: f.event.severity, status: "open" as const }));
}

export interface Timeline {
  frame: TrackFrame | null;
  recent: TrackFrame[];
  live: boolean;
  playing: boolean;
  speed: number;
  start: number;
  end: number;
  toggle: () => void;
  seek: (t: number) => void;
  goLive: () => void;
  setSpeed: (s: number) => void;
}

export function useTimeline(incoming: TrackFrame | null): Timeline {
  const [buffer, setBuffer] = useState<TrackFrame[]>([]);
  const [cursor, setCursor] = useState<number | null>(null); // null = follow the live stream
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const run = incoming ? `${incoming.camera_id}/${incoming.run_id}` : "";

  useEffect(() => {
    setBuffer((b) => (incoming ? pushFrame(b, incoming) : []));
  }, [incoming]);

  useEffect(() => {
    setCursor(null);
    setPlaying(true);
  }, [run]);

  // The newest frame reaches the buffer one render later.
  const end = Math.max(buffer[buffer.length - 1]?.t ?? 0, incoming?.t ?? 0);
  const endRef = useRef(end);
  endRef.current = end;

  const replaying = cursor !== null && playing;
  useEffect(() => {
    if (!replaying) return;
    let last = performance.now();
    const id = setInterval(() => {
      const now = performance.now();
      const step = ((now - last) / 1000) * speed;
      last = now;
      // Caught up with the newest frame: that is live again.
      setCursor((c) => (c === null || c + step >= endRef.current ? null : c + step));
    }, TICK_MS);
    return () => clearInterval(id);
  }, [replaying, speed]);

  const goLive = useCallback(() => {
    setCursor(null);
    setPlaying(true);
  }, []);
  const seek = useCallback((t: number) => {
    setCursor(t);
    setPlaying(false);
  }, []);
  const toggle = useCallback(() => {
    if (cursor === null) {
      setCursor(endRef.current);
      setPlaying(false);
    } else setPlaying((p) => !p);
  }, [cursor]);

  const i = cursor === null ? buffer.length - 1 : indexAt(buffer, cursor);
  return {
    frame: cursor === null ? incoming : (buffer[i] ?? null),
    recent: recentFrames(buffer, i),
    live: cursor === null,
    playing: cursor === null || playing,
    speed,
    start: buffer[0]?.t ?? 0,
    end,
    toggle,
    seek,
    goLive,
    setSpeed,
  };
}
