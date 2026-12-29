import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import type { Incident } from "./types";

const POLL_MS = 3000; // answers come from a phone, not over the live stream

/** Who was told about the critical alerts of a camera, kept up to date. */
export function useIncidents(cameraId: string, refreshKey: number) {
  const [incidents, setIncidents] = useState<Incident[]>([]);

  useEffect(() => {
    if (!cameraId) return;
    let stop = false;
    const load = () =>
      api
        .incidents(cameraId)
        .then((rows) => !stop && setIncidents(rows))
        .catch((e) => console.warn("incidents", e));
    void load();
    const id = setInterval(load, POLL_MS);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, [cameraId, refreshKey]);

  const acknowledge = useCallback(async (id: number) => {
    const row = await api.acknowledge(id);
    setIncidents((all) => all.map((i) => (i.id === id ? row : i)));
  }, []);

  return { incidents: incidents.filter((i) => i.camera_id === cameraId), acknowledge };
}
