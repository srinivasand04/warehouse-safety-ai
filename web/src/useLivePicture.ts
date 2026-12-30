import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { CameraMap, TrackFrame } from "./types";

const OFFLINE_MS = 5000;
const RATE_WINDOW_S = 6;
const LOAD_TIMEOUT_MS = 3000;
const same = (a: TrackFrame | null, b: TrackFrame | null) =>
  a?.run_id === b?.run_id && a?.frame === b?.frame;

/** One picture at a time. If loading is slower than the camera, pictures are skipped, never queued. */
export function useLivePicture(camera: CameraMap | null, frame: TrackFrame | null) {
  const [loading, setLoading] = useState<TrackFrame | null>(null);
  const [shown, setShown] = useState<TrackFrame | null>(null); // the frame whose picture is visible
  const busy = useRef(false);
  const live = camera?.live ?? false;

  useEffect(() => {
    busy.current = false;
    setLoading(null);
    setShown(null);
  }, [camera?.camera_id]);

  useEffect(() => {
    if (!live || !frame || frame.camera_id !== camera?.camera_id) return;
    if (busy.current || same(frame, loading)) return;
    busy.current = true;
    setLoading(frame);
  }, [live, frame, loading, shown, camera?.camera_id]);

  useEffect(() => {
    const t = setTimeout(() => (busy.current = false), LOAD_TIMEOUT_MS); // a request got stuck
    return () => clearTimeout(t);
  }, [loading]);

  const onLoad = useCallback(() => {
    busy.current = false;
    setShown(loading);
  }, [loading]);
  const onError = useCallback(() => void (busy.current = false), []);
  return { src: loading ? api.pictureUrl(loading) : null, shown, onLoad, onError };
}

/** Is a live camera sending, and how many pictures per second are checked (null = not known yet)?
 *  A frozen or slow picture must never look like a safe floor. */
export function useOnline(camera: CameraMap | null, newest: TrackFrame | null) {
  const [online, setOnline] = useState(false);
  const [fps, setFps] = useState<number | null>(null);
  const seen = useRef<{ run: string; times: number[] }>({ run: "", times: [] });
  const live = camera?.live ?? false;
  useEffect(() => {
    if (!live || !newest) return setOnline(false);
    const run = `${newest.camera_id}/${newest.run_id}`;
    if (seen.current.run !== run) {
      seen.current = { run, times: [] };
      setFps(null);
    }
    const { times } = seen.current;
    times.push(newest.t);
    while (newest.t - times[0] > RATE_WINDOW_S) times.shift();
    const span = newest.t - times[0];
    if (span >= RATE_WINDOW_S / 2) setFps((times.length - 1) / span);

    const left = Date.parse(newest.emitted_at) + OFFLINE_MS - Date.now();
    setOnline(left > 0);
    if (left <= 0) return;
    const t = setTimeout(() => setOnline(false), Math.min(left, OFFLINE_MS));
    return () => clearTimeout(t);
  }, [live, newest]);
  return { online: !live || online, fps: live ? fps : null };
}
