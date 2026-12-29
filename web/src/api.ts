import type { AlertPage, AlertStatus, CameraMap, DemoRun, Health, Incident, Severity, Stats } from "./types";

export const API_URL: string = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(
  /\/$/,
  "",
);

export function wsUrl(path: string): string {
  return API_URL.replace(/^http/, "ws") + path;
}

async function getJson<T>(path: string, params: Record<string, string | number | undefined> = {}) {
  const url = new URL(API_URL + path);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== "") url.searchParams.set(k, String(v));
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${path}`);
  return (await res.json()) as T;
}

async function postJson<T>(path: string, body?: object) {
  const res = await fetch(API_URL + path, {
    method: "POST",
    ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${path}`);
  return (await res.json()) as T;
}

export interface AlertQuery {
  camera_id?: string;
  run_id?: string;
  severity?: Severity;
  status?: AlertStatus;
  limit?: number;
  offset?: number;
}

export const api = {
  health: () => getJson<Health>("/health"),
  alerts: (q: AlertQuery = {}) => getJson<AlertPage>("/alerts", { ...q }),
  stats: (camera_id?: string) => getJson<Stats>("/stats", { camera_id }),
  cameras: () => getJson<CameraMap[]>("/cameras"),
  play: (camera_id: string) =>
    postJson<DemoRun>(`/cameras/${encodeURIComponent(camera_id)}/play`),
  incidents: (camera_id: string) => getJson<Incident[]>("/incidents", { camera_id, limit: 5 }),
  acknowledge: (id: number) => postJson<Incident>(`/incidents/${id}/ack`, { by: "Dashboard" }),
  mapImageUrl: (camera_id: string) =>
    `${API_URL}/cameras/${encodeURIComponent(camera_id)}/map.png`,
  videoUrl: (camera_id: string) => `${API_URL}/cameras/${encodeURIComponent(camera_id)}/video`,
};
