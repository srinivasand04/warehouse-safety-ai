import type { CheckResult } from "../appCheck";
import type { CameraMap } from "../types";
import type { SystemCheck } from "../useAppCheck";
import { cameraLabel } from "./PlayPanel";

interface Props {
  cameras: CameraMap[];
  system: SystemCheck[];
  results: Record<string, CheckResult>;
  running: boolean;
  onStart: (cameras: CameraMap[]) => void;
  onStop: () => void;
}

const TEXT = { waiting: "Waiting", running: "Running…", pass: "PASS", fail: "FAIL" } as const;

/** Tests the running app: every recording is played, and its alerts must be exactly right. */
export function CheckPanel({ cameras, system, results, running, onStart, onStop }: Props) {
  const done = Object.values(results).filter((r) => r.status === "pass" || r.status === "fail");
  const failed = done.filter((r) => r.status === "fail").length + system.filter((s) => !s.ok).length;
  const complete = !running && done.length > 0 && done.length === cameras.length;
  const failedCameras = cameras.filter((c) => results[c.camera_id]?.status === "fail");
  return (
    <section className="panel check" aria-label="Check the app">
      <div className="check-head">
        <h2>Check the app</h2>
        <span role="status" className={failed ? "text-critical" : complete ? "text-ok" : "muted"}>
          {running
            ? `${done.length} of ${cameras.length} done${failed ? `, ${failed} failed` : ""}. You can watch each one below.`
            : complete
              ? failed
                ? `${failed} check(s) failed`
                : `Everything works: ${done.length} of ${cameras.length} scenarios passed`
              : "Plays every scenario and compares its alerts with the right answer. Takes about 3 minutes."}
        </span>
        {running ? (
          <button onClick={onStop}>Stop</button>
        ) : (
          <>
            {failedCameras.length > 0 && <button onClick={() => onStart(failedCameras)}>Repeat failed</button>}
            <button className="play-btn" disabled={cameras.length === 0} onClick={() => onStart(cameras)}>
              {done.length ? "Check again" : "Start the check"}
            </button>
          </>
        )}
      </div>
      {cameras.length === 0 && <p className="empty">No recordings found. Run scripts\demo.ps1 up first.</p>}
      {system.length > 0 && (
        <ul className="check-system">
          {system.map((s) => (
            <li key={s.name}>
              <b className={s.ok ? "text-ok" : "text-critical"}>{s.ok ? "PASS" : "FAIL"}</b> {s.name}: {s.detail}
            </li>
          ))}
        </ul>
      )}
      <table>
        <thead>
          <tr>
            <th>Scenario</th>
            <th>What should happen</th>
            <th>Result</th>
            <th>Alerts seen</th>
          </tr>
        </thead>
        <tbody>
          {cameras.map((c) => {
            const r = results[c.camera_id];
            return (
              <tr key={c.camera_id}>
                <td>{cameraLabel(c.camera_id)}</td>
                <td className="wrap">{c.expected ?? "No alert"}</td>
                <td className={r?.status === "pass" ? "text-ok" : r?.status === "fail" ? "text-critical" : "muted"}>
                  <b>{r ? TEXT[r.status] : "–"}</b>
                </td>
                <td className="wrap">{r?.detail}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
