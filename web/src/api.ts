import type { AlertPage, AlertStatus, CameraMap, DemoRun, Health, Incident, Session, Severity, Stats, TrackFrame } from "./types";

export const API_URL: string = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(
  /\/$/,
  "",
);

export function wsUrl(path: string): string {
  return API_URL.replace(/^http/, "ws") + path;
}

/** Fired when the server wants a (new) login. */
export const LOGIN_NEEDED = "safefloor:login-needed";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/** fetch with the session cookie; errors become an ApiError. */
export async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const res = await fetch(path.startsWith("http") ? path : API_URL + path, { ...init, credentials: "include" });
  if (res.ok) return res;
  if (res.status === 401 && path !== "/login") window.dispatchEvent(new Event(LOGIN_NEEDED));
  throw new ApiError(res.status, `${res.status} ${res.statusText} for ${path}`);
}

async function getJson<T>(path: string, params: Record<string, string | number | undefined> = {}) {
  const url = new URL(API_URL + path);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== "") url.searchParams.set(k, String(v));
  }
  const res = await request(url.href);
  return (await res.json()) as T;
}

async function postJson<T>(path: string, body?: object) {
  const res = await request(path, {
    method: "POST",
    ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  });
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
  session: () => getJson<Session>("/session"),
  login: (password: string) =>
    request("/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password }),
    }),
  logout: () => request("/logout", { method: "POST" }),
  health: () => getJson<Health>("/health"),
  alerts: (q: AlertQuery = {}) => getJson<AlertPage>("/alerts", { ...q }),
  stats: (camera_id?: string) => getJson<Stats>("/stats", { camera_id }),
  cameras: () => getJson<CameraMap[]>("/cameras"),
  play: (camera_id: string) =>
    postJson<DemoRun>(`/cameras/${encodeURIComponent(camera_id)}/play`),
  incidents: (camera_id: string) => getJson<Incident[]>("/incidents", { camera_id, limit: 5 }),
  acknowledge: (id: number) => postJson<Incident>(`/incidents/${id}/ack`, { by: "Dashboard" }),
  pictureUrl: (f: TrackFrame) =>
    `${API_URL}/cameras/${encodeURIComponent(f.camera_id)}/pictures/${encodeURIComponent(f.run_id)}/${f.frame}`,
  mapImageUrl: (camera_id: string) =>
    `${API_URL}/cameras/${encodeURIComponent(camera_id)}/map.png`,
  videoUrl: (camera_id: string) => `${API_URL}/cameras/${encodeURIComponent(camera_id)}/video`,
};
