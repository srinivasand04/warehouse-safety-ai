import type { FeedItem } from "./liveState";
import type { TrackFrame } from "./types";

export interface Warning {
  trackIds: number[];
  leadS: number; // time to the collision when the first alert came
  leftS: number; // what remains of it now (0 = the moment has passed)
}

/** The newest pair in danger at the time of the frame, and how early the first alert for it came. */
export function currentWarning(feed: FeedItem[], frame: TrackFrame | null): Warning | null {
  if (!frame) return null;
  const first = new Map<string, FeedItem>();
  for (const f of feed) {
    const { alert, event } = f;
    if (alert.run_id !== frame.run_id || alert.kind !== "collision" || event.event !== "opened") continue;
    if (event.t > frame.t || alert.min_ttc_s === null) continue;
    const key = alert.track_ids.join("-");
    const old = first.get(key);
    if (!old || event.t < old.event.t) first.set(key, f);
  }
  let best: FeedItem | null = null;
  for (const f of first.values()) if (!best || f.event.t > best.event.t) best = f;
  if (!best) return null;
  const leadS = best.alert.min_ttc_s!;
  return {
    trackIds: best.alert.track_ids,
    leadS,
    leftS: Math.max(0, best.event.t + leadS - frame.t),
  };
}
