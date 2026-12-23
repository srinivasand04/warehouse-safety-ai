import type { AlertPage, AlertStatus, CameraMap, DemoRun, Severity, Stats } from "./types";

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

export interface AlertQuery {
  camera_id?: string;
  severity?: Severity;
  status?: AlertStatus;
  limit?: number;
  offset?: number;
}

export const api = {
  alerts: (q: AlertQuery = {}) => getJson<AlertPage>("/alerts", { ...q }),
  stats: (camera_id?: string) => getJson<Stats>("/stats", { camera_id }),
  cameras: () => getJson<CameraMap[]>("/cameras"),
  play: async (camera_id: string) => {
    const path = `/cameras/${encodeURIComponent(camera_id)}/play`;
    const res = await fetch(API_URL + path, { method: "POST" });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${path}`);
    return (await res.json()) as DemoRun;
  },
  mapImageUrl: (camera_id: string) =>
    `${API_URL}/cameras/${encodeURIComponent(camera_id)}/map.png`,
  videoUrl: (camera_id: string) => `${API_URL}/cameras/${encodeURIComponent(camera_id)}/video`,
};
