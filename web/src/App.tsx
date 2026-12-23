import { useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { AlertFeed } from "./components/AlertFeed";
import { FloorMap } from "./components/FloorMap";
import { HistoryTable } from "./components/HistoryTable";
import { StatsBar } from "./components/StatsBar";
import type { CameraMap, Stats } from "./types";
import { latestCamera } from "./liveState";
import { useLiveStream } from "./useLiveStream";

const REFRESH_DEBOUNCE_MS = 300;

export default function App() {
  const live = useLiveStream();
  const [cameras, setCameras] = useState<CameraMap[]>([]);
  const [cameraId, setCameraId] = useState<string>("");
  const [stats, setStats] = useState<Stats | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    api.cameras().then(setCameras).catch((e) => console.warn("cameras", e));
  }, []);

  // One camera on screen: the chosen one, else the one sending now, else the first configured.
  const activeId = cameraId || latestCamera(live.frames) || cameras[0]?.camera_id || "";
  const camera = cameras.find((c) => c.camera_id === activeId) ?? null;
  const cameraIds = useMemo(
    () => [...new Set([...cameras.map((c) => c.camera_id), ...Object.keys(live.frames)])],
    [cameras, live.frames],
  );

  // Alerts changed -> refresh REST data (debounced: a burst of events = one request).
  useEffect(() => {
    const t = setTimeout(() => setRefreshKey((k) => k + 1), REFRESH_DEBOUNCE_MS);
    return () => clearTimeout(t);
  }, [live.alertVersion]);

  useEffect(() => {
    api.stats(activeId || undefined).then(setStats).catch((e) => console.warn("stats", e));
  }, [activeId, refreshKey]);

  const openAlerts = Object.values(live.openAlerts);
  const openHere = openAlerts.filter((a) => !activeId || a.camera_id === activeId);
  const feed = live.feed.filter((f) => !activeId || f.alert.camera_id === activeId);

  return (
    <div className="app">
      <StatsBar stats={stats} openNow={openHere.length} status={live.status} />
      {cameraIds.length > 1 && (
        <nav className="cameras">
          Camera{" "}
          <select value={activeId} onChange={(e) => setCameraId(e.target.value)}>
            {cameraIds.map((id) => (
              <option key={id}>{id}</option>
            ))}
          </select>
        </nav>
      )}
      <main className="grid">
        <FloorMap
          camera={camera}
          frame={live.frames[activeId] ?? null}
          openAlerts={openHere}
          selected={selected}
        />
        <AlertFeed items={feed} selected={selected} onSelect={setSelected} />
        <HistoryTable
          cameraId={activeId || undefined}
          refreshKey={refreshKey}
          selected={selected}
          onSelect={setSelected}
        />
      </main>
    </div>
  );
}
