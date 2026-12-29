import type { Warning } from "../leadTime";

/** The key number: how long before the collision the warning came. */
export function LeadTime({ warning, seen }: { warning: Warning | null; seen: boolean }) {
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
