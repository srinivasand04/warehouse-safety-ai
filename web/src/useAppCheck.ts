import { useCallback, useEffect, useRef, useState } from "react";
import { api, request } from "./api";
import { checkCamera, type CheckResult } from "./appCheck";
import type { LiveState } from "./liveState";
import type { CameraMap } from "./types";

export interface SystemCheck {
  name: string;
  ok: boolean;
  detail: string;
}

/** The parts everything else depends on. */
async function checkSystem(cameras: CameraMap[], live: LiveState): Promise<SystemCheck[]> {
  const health = await api.health().catch(() => null);
  const videos = cameras.filter((c) => c.has_video);
  const loads = await Promise.all(
    videos.map((c) =>
      request(api.videoUrl(c.camera_id), { headers: { Range: "bytes=0-99" } })
        .then((r) => r.ok)
        .catch(() => false),
    ),
  );
  const good = loads.filter(Boolean).length;
  return [
    { name: "Database", ok: health?.database ?? false, detail: health ? "answers" : "the API does not answer" },
    { name: "Event stream", ok: health?.consumer === "running", detail: health?.consumer ?? "unknown" },
    { name: "Live connection", ok: live.status === "open", detail: live.status },
    { name: "Videos", ok: good > 0 && good === videos.length, detail: `${good} of ${videos.length} load` },
  ];
}

export function useAppCheck(cameras: CameraMap[], live: LiveState, show: (cameraId: string) => void) {
  const [system, setSystem] = useState<SystemCheck[]>([]);
  const [results, setResults] = useState<Record<string, CheckResult>>({});
  const [running, setRunning] = useState(false);
  const run = useRef(0); // a new number stops the previous run
  const liveRef = useRef(live);
  liveRef.current = live;

  useEffect(() => () => void run.current++, []);

  const checked = cameras.filter((c) => c.can_play && c.expected_alerts);

  const start = useCallback(
    async (list: CameraMap[]) => {
      const mine = ++run.current;
      const stopped = () => run.current !== mine;
      setRunning(true);
      setSystem([]);
      setResults(Object.fromEntries(list.map((c) => [c.camera_id, { status: "waiting", detail: "" }])));
      const parts = await checkSystem(cameras, liveRef.current);
      if (stopped()) return;
      setSystem(parts);
      for (const camera of list) {
        const id = camera.camera_id;
        show(id);
        setResults((r) => ({ ...r, [id]: { status: "running", detail: "" } }));
        const result = await checkCamera(
          camera,
          {
            play: api.play,
            alerts: async (camera_id, run_id) => (await api.alerts({ camera_id, run_id, limit: 100 })).items,
            incidents: api.incidents,
            frame: (cam) => liveRef.current.frames[cam] ?? null,
            sleep: (ms) => new Promise((done) => setTimeout(done, ms)),
            now: () => performance.now(),
          },
          stopped,
        );
        if (!result || stopped()) return;
        setResults((r) => ({ ...r, [id]: result }));
      }
      setRunning(false);
    },
    [cameras, show],
  );

  const stop = useCallback(() => {
    run.current++;
    setRunning(false);
    setResults((r) => Object.fromEntries(Object.entries(r).filter(([, v]) => v.status === "pass" || v.status === "fail")));
  }, []);

  return { checked, system, results, running, start, stop };
}
