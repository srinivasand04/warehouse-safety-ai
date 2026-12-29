// Plays a recording through the whole running app and compares the result with the right answer.
import type { Alert, CameraMap, DemoRun, ExpectedAlert, Incident, TrackFrame } from "./types";

export type CheckStatus = "waiting" | "running" | "pass" | "fail";

export interface CheckResult {
  status: CheckStatus;
  detail: string;
}

export interface CheckDeps {
  play: (cameraId: string) => Promise<DemoRun>;
  alerts: (cameraId: string, runId: string) => Promise<Alert[]>;
  incidents: (cameraId: string) => Promise<Incident[]>;
  frame: (cameraId: string) => TrackFrame | null; // newest position from the live stream
  sleep: (ms: number) => Promise<void>;
  now: () => number;
}

const STEP_MS = 250;
const START_MS = 30_000; // a busy PC can need 10 s
const SETTLE_MS = 15_000; // for the last events to reach the database
const NOTIFY_MS = 10_000;

const name = (a: Pick<ExpectedAlert, "source" | "kind" | "severity" | "track_ids">) =>
  a.source === "forecast"
    ? `forecast ${a.track_ids.map((i) => `#${i}`).join("+")}`
    : `${a.severity?.toLowerCase()} ${a.kind} ${a.track_ids.map((i) => `#${i}`).join("+")}`;

/** What was missing and what was too much; both empty = exactly right. */
export function compareAlerts(expected: ExpectedAlert[], got: Alert[]) {
  const [want, have] = [new Set(expected.map(name)), new Set(got.map(name))];
  return {
    missing: [...want].filter((x) => !have.has(x)),
    extra: [...have].filter((x) => !want.has(x)),
    have: [...have],
  };
}

/** Runs one camera. Returns null when stopped by the user. */
export async function checkCamera(
  camera: CameraMap,
  d: CheckDeps,
  stopped: () => boolean,
): Promise<CheckResult | null> {
  const id = camera.camera_id;
  const fail = (detail: string): CheckResult => ({ status: "fail", detail });
  /** Waits until the condition holds; false = it took too long. */
  const until = async (ok: () => boolean | Promise<boolean>, ms: number) => {
    const end = d.now() + ms;
    while (!stopped()) {
      if (await ok()) return true;
      if (d.now() >= end) return false;
      await d.sleep(STEP_MS);
    }
    return false;
  };
  try {
    const run = await d.play(id);
    const live = await until(() => d.frame(id)?.run_id === run.run_id, START_MS);
    if (stopped()) return null;
    if (!live) return fail("No positions arrived on the live stream");

    const end = d.now() + run.duration_s * 1000 + 1500;
    await until(() => d.now() >= end, run.duration_s * 1000 + 5000);
    let alerts: Alert[] = [];
    const settled = await until(async () => {
      alerts = await d.alerts(id, run.run_id);
      const { missing } = compareAlerts(camera.expected_alerts ?? [], alerts);
      return missing.length === 0 && alerts.every((a) => a.status === "closed");
    }, SETTLE_MS);
    if (stopped()) return null;

    const { missing, extra, have } = compareAlerts(camera.expected_alerts ?? [], alerts);
    if (missing.length || extra.length) {
      const parts = [missing.length && `missing: ${missing.join(", ")}`, extra.length && `not expected: ${extra.join(", ")}`];
      return fail(parts.filter(Boolean).join("; "));
    }
    if (!settled) return fail("An alert stayed open after the end");

    if (alerts.some((a) => a.severity === "CRITICAL")) {
      const told = await until(
        async () => (await d.incidents(id)).some((i) => i.run_id === run.run_id),
        NOTIFY_MS,
      );
      if (stopped()) return null;
      if (!told) return fail("Alerts are right, but the notifier did not pick up the critical one");
    }
    return { status: "pass", detail: have.length ? have.join(", ") : "no alert, as it should be" };
  } catch (e) {
    if (stopped()) return null;
    return fail(e instanceof Error ? e.message : String(e));
  }
}
