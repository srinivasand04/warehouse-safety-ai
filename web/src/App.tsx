import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { AlertFeed } from "./components/AlertFeed";
import { CameraFeed } from "./components/CameraFeed";
import { FloorMap } from "./components/FloorMap";
import { HistoryTable } from "./components/HistoryTable";
import { cameraLabel, PlayPanel } from "./components/PlayPanel";
import type { FocusRequest } from "./components/Scene3D";
import { StatsBar } from "./components/StatsBar";
import { ThreatToasts } from "./components/ThreatToasts";
import { TimelineBar } from "./components/TimelineBar";
import type { CameraMap, Stats } from "./types";
import { latestCamera, type FeedItem } from "./liveState";
import { alertsAt, useTimeline } from "./timeline";
import { useLiveStream } from "./useLiveStream";
import { useThreatNotifier } from "./useThreatNotifier";

// three.js is most of the download, so it is loaded only when the 3D view opens.
const Scene3D = lazy(() => import("./components/Scene3D"));
const REFRESH_DEBOUNCE_MS = 300;

export default function App() {
  const live = useLiveStream();
  const notifier = useThreatNotifier(live.feed);
  const [cameras, setCameras] = useState<CameraMap[]>([]);
  const [cameraId, setCameraId] = useState<string>("");
  const [stats, setStats] = useState<Stats | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [mode, setMode] = useState<"3d" | "2d">("3d");
  const [no3d, setNo3d] = useState(false);
  const [focus, setFocus] = useState<FocusRequest | null>(null);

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

  const timeline = useTimeline(live.frames[activeId] ?? null);
  const { frame } = timeline;
  const openHere = useMemo(
    () => Object.values(live.openAlerts).filter((a) => !activeId || a.camera_id === activeId),
    [live.openAlerts, activeId],
  );
  // While rewinding, show the alerts of that moment, not those of now.
  const shownAlerts = useMemo(
    () => (timeline.live || !frame ? openHere : alertsAt(live.feed, frame.run_id, frame.t)),
    [timeline.live, frame, openHere, live.feed],
  );
  const feed = live.feed.filter((f) => !activeId || f.alert.camera_id === activeId);

  const focusOn = useCallback((ids: number[]) => setFocus((f) => ({ ids, n: (f?.n ?? 0) + 1 })), []);
  const pickAlert = (id: string) => {
    setSelected(id);
    const item = live.feed.find((f) => f.alert.alert_id === id);
    if (item) focusOn(item.alert.track_ids);
  };
  const showThreat = (f: FeedItem) => {
    if (f.alert.camera_id !== activeId) setCameraId(f.alert.camera_id);
    notifier.dismiss(f.key);
    setSelected(f.alert.alert_id);
    focusOn(f.alert.track_ids);
  };
  const fallback = useCallback(() => {
    setNo3d(true);
    setMode("2d");
  }, []);

  return (
    <div className="app">
      <StatsBar stats={stats} openNow={openHere.length} status={live.status} />
      <nav className="toolbar">
        {cameraIds.length > 1 && (
          <label>
            Camera{" "}
            <select value={activeId} onChange={(e) => setCameraId(e.target.value)}>
              {cameraIds.map((id) => (
                <option key={id} value={id}>
                  {cameraLabel(id)}
                </option>
              ))}
            </select>
          </label>
        )}
        {camera?.can_play && (
          <PlayPanel
            key={activeId}
            camera={camera}
            frame={live.frames[activeId] ?? null}
            onPlay={() => {
              setCameraId(activeId); // stay on this one while it plays
              timeline.goLive();
            }}
          />
        )}
        <div className="btn-group" role="group" aria-label="Map type">
          <button aria-pressed={mode === "3d"} disabled={no3d} onClick={() => setMode("3d")}>
            3D
          </button>
          <button aria-pressed={mode === "2d"} onClick={() => setMode("2d")}>
            2D map
          </button>
        </div>
        {no3d && <span className="muted">3D needs WebGL, which this browser does not offer.</span>}
        <span className="toolbar-end">
          Notify me:
          <button aria-pressed={notifier.sound} onClick={notifier.toggleSound}>
            Sound
          </button>
          <button
            aria-pressed={notifier.desktop === "on"}
            disabled={notifier.desktop === "unsupported" || notifier.desktop === "blocked"}
            title={notifier.desktop === "blocked" ? "Blocked in the browser's site settings" : undefined}
            onClick={() => void notifier.toggleDesktop()}
          >
            Desktop pop-up{notifier.desktop === "blocked" && " (blocked)"}
          </button>
        </span>
      </nav>
      <main className="grid">
        {mode === "3d" ? (
          <section className="panel stage">
            {camera?.expected && (
              <p className="expected" role="note">
                <strong>What should happen:</strong> {camera.expected}
              </p>
            )}
            <Suspense fallback={<p className="empty">Loading the 3D view…</p>}>
              <Scene3D
                camera={camera}
                frame={frame}
                recent={timeline.recent}
                alerts={shownAlerts}
                focus={focus}
                onFail={fallback}
              />
            </Suspense>
            <TimelineBar timeline={timeline} />
          </section>
        ) : (
          <div className="stage">
            <FloorMap camera={camera} frame={frame} openAlerts={shownAlerts} selected={selected} />
            <TimelineBar timeline={timeline} />
          </div>
        )}
        <aside className="side">
          <CameraFeed
            camera={camera}
            frame={frame}
            alerts={shownAlerts}
            moving={timeline.playing}
            speed={timeline.live ? 1 : timeline.speed}
          />
          <AlertFeed items={feed} selected={selected} onSelect={pickAlert} />
        </aside>
        <HistoryTable
          cameraId={activeId || undefined}
          refreshKey={refreshKey}
          selected={selected}
          onSelect={setSelected}
        />
      </main>
      <ThreatToasts items={notifier.toasts} onShow={showThreat} onDismiss={notifier.dismiss} />
    </div>
  );
}
