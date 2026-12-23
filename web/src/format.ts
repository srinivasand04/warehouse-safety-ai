import type { Alert } from "./types";

export function describeAlert(a: Pick<Alert, "kind" | "track_ids" | "zone">): string {
  if (a.kind === "collision") {
    const [forklift, person] = a.track_ids;
    return `Forklift #${forklift} ↔ person #${person}`;
  }
  return `Person #${a.track_ids[0]} in ${a.zone ?? "danger zone"}`;
}

export function metrics(a: Pick<Alert, "min_ttc_s" | "min_distance_m">): string {
  const parts: string[] = [];
  if (a.min_ttc_s !== null) parts.push(`TTC ${a.min_ttc_s.toFixed(1)} s`);
  if (a.min_distance_m !== null) parts.push(`${a.min_distance_m.toFixed(1)} m`);
  return parts.join(" · ");
}

export function clock(iso: string): string {
  return new Date(iso).toLocaleTimeString([], { hour12: false });
}
