import type { Warning } from "../leadTime";

const MIN_FPS = 5; // measured: at about 4 a near miss got no early warning

interface Props {
  warning: Warning | null;
  seen: boolean;
  online?: boolean; // false = a live camera that sends nothing
  fps?: number | null; // pictures checked per second, live cameras only
}

/** The key number: how long before the collision the warning came. */
export function LeadTime({ warning, seen, online = true, fps = null }: Props) {
  if (!online) {
    return (
      <div className="lead lead-offline" role="alert">
        <strong>{seen ? "Camera lost" : "Camera is not running"}</strong>
        <span>{seen ? "No new picture. Nobody is being watched." : "Start it with: scripts\\demo.ps1 live"}</span>
      </div>
    );
  }
  if (!warning && fps !== null && fps < MIN_FPS) {
    return (
      <div className="lead lead-offline" role="alert">
        <strong>Too slow to be safe</strong>
        <span>Only {Math.round(fps)} pictures per second are checked. Short dangers can be missed.</span>
      </div>
    );
  }
  if (!warning) {
    return (
      <div className="lead">
        <strong>{seen ? "No collision predicted" : "Waiting for the camera"}</strong>
      </div>
    );
  }
  const [forklift, person] = warning.trackIds;
  const who = `Forklift #${forklift} and person #${person}`;
  const early = warning.leadS.toFixed(1);
  if (warning.leftS > 0) {
    return (
      <div className="lead lead-danger">
        <strong className="mono">Collision in {warning.leftS.toFixed(1)} s</strong>
        <span>
          {who}, if nobody reacts. Warned {early} s ahead.
        </span>
      </div>
    );
  }
  return (
    <div className="lead lead-warned">
      <strong>Warned {early} s ahead</strong>
      <span>{who}: the predicted moment of the collision has passed.</span>
    </div>
  );
}
