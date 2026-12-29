import type { Alert } from "../types";

/** Stands in for a siren on the floor, the only warning fast enough for the people in danger. */
export function Siren({ alerts }: { alerts: Alert[] }) {
  if (!alerts.some((a) => a.severity === "CRITICAL")) return null;
  return (
    <div className="siren" role="status">
      <span>🚨 Floor siren ON (simulated)</span>
    </div>
  );
}
