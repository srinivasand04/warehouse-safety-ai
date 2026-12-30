import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { api, LOGIN_NEEDED } from "./api";
import { AlertFeed } from "./components/AlertFeed";
import { CameraFeed } from "./components/CameraFeed";
import { FloorMap } from "./components/FloorMap";
import { HistoryTable } from "./components/HistoryTable";
import { IncidentPanel } from "./components/IncidentPanel";
import { CheckPanel } from "./components/CheckPanel";
import { cameraLabel, PlayPanel } from "./components/PlayPanel";
import type { FocusRequest } from "./components/Scene3D";
import { LeadTime } from "./components/LeadTime";
import { Siren } from "./components/Siren";
import { StatsBar } from "./components/StatsBar";
import { ThreatToasts } from "./components/ThreatToasts";
import { TimelineBar } from "./components/TimelineBar";
import type { CameraMap, Stats } from "./types";
import { currentWarning } from "./leadTime";
import { latestCamera, type FeedItem } from "./liveState";
import { alertsAt, useTimeline } from "./timeline";
import { useAppCheck } from "./useAppCheck";
import { useIncidents } from "./useIncidents";
import { useLiveStream } from "./useLiveStream";
import { useOnline } from "./useLivePicture";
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
  const [mode, setMode] = useState<"video" | "3d" | "2d" | null>(null); // null = the best one for the camera
  const [no3d, setNo3d] = useState(false);
  const [focus, setFocus] = useState<FocusRequest | null>(null);

  const [loginRequired, setLoginRequired] = useState(false);
  useEffect(() => {
    api.session().then((s) => setLoginRequired(s.login_required)).catch(() => undefined);
  }, []);
  const logout = () =>
    api
      .logout()
      .then(() => window.dispatchEvent(new Event(LOGIN_NEEDED)))
      .catch((e) => console.warn("logout", e));

  useEffect(() => {
    api.cameras().then(setCameras).catch((e) => console.warn("cameras", e));
  }, []);

  // One camera on screen: the chosen one, else the one sending now, else the first configured.
  const activeId = cameraId || latestCamera(live.frames) || cameras[0]?.camera_id || "";
  const camera = cameras.find((c) => c.camera_id === activeId) ?? null;
  const hasVideo = (camera?.has_video || camera?.live) ?? false;
  const newest = live.frames[activeId] ?? null;
  const { online, fps } = useOnline(camera, newest);
  const wanted = mode ?? (hasVideo ? "video" : "3d");
  const view = wanted === "video" && !hasVideo ? "3d" : wanted;
  const shown = view === "3d" && no3d ? "2d" : view;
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

  const [checking, setChecking] = useState(false); // the "Check the app" panel is open
  const showCamera = useCallback((id: string) => {
    setCameraId(id);
    setSelected(null);
  }, []);
  const check = useAppCheck(cameras, live, showCamera);

  const { incidents, acknowledge } = useIncidents(activeId, refreshKey);
  const timeline = useTimeline(newest);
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

  const warning = useMemo(() => currentWarning(live.feed, frame), [live.feed, frame]);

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
  const fallback = useCallback(() => setNo3d(true), []);
  const video = (large: boolean) => (
    <CameraFeed
      camera={camera}
      frame={frame}
      alerts={shownAlerts}
      moving={timeline.playing}
      speed={timeline.live ? 1 : timeline.speed}
      large={large}
    />
  );
  const map = <FloorMap camera={camera} frame={frame} openAlerts={shownAlerts} selected={selected} />;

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
        {camera?.can_play && !check.running && (
          <PlayPanel
            key={activeId}
            camera={camera}
            frame={newest}
            onPlay={() => {
              setCameraId(activeId); // stay on this one while it plays
              timeline.goLive();
            }}
          />
        )}
        <div className="btn-group" role="group" aria-label="View type">
          <button
            aria-pressed={shown === "video"}
            disabled={!hasVideo}
            title={hasVideo ? undefined : "This scenario has positions only, no video"}
            onClick={() => setMode("video")}
          >
            Video
          </button>
          <button aria-pressed={shown === "3d"} disabled={no3d} onClick={() => setMode("3d")}>
            3D
          </button>
          <button aria-pressed={shown === "2d"} onClick={() => setMode("2d")}>
            2D map
          </button>
        </div>
        {no3d && <span className="muted">3D needs WebGL, which this browser does not offer.</span>}
        <button aria-pressed={checking} onClick={() => setChecking(!checking)}>
          ✓ Check the app
        </button>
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
          {loginRequired && <button onClick={() => void logout()}>Log out</button>}
        </span>
      </nav>
      {checking && (
        <CheckPanel
          cameras={check.checked}
          system={check.system}
          results={check.results}
          running={check.running}
          onStart={(list) => void check.start(list)}
          onStop={check.stop}
        />
      )}
      <main className="grid">
        <section className="panel stage">
          <LeadTime warning={warning} seen={frame !== null} online={online || !timeline.live} fps={fps} />
          {camera?.live && newest?.run_id.startsWith("test-") && (
            <p className="expected" role="note">
              <strong>Test:</strong> a video plays as if it were the camera. Set CAMERA_URL in .env for a real one.
            </p>
          )}
          {camera?.expected && (
            <p className="expected" role="note">
              <strong>What should happen:</strong> {camera.expected}
            </p>
          )}
          {shown === "video" && video(true)}
          {shown === "2d" && map}
          {shown === "3d" && (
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
          )}
          <TimelineBar timeline={timeline} />
        </section>
        <aside className="side">
          {shown === "video" ? map : video(false)}
          <IncidentPanel incidents={incidents} onAcknowledge={acknowledge} />
          <AlertFeed items={feed} selected={selected} onSelect={pickAlert} />
        </aside>
        <HistoryTable
          cameraId={activeId || undefined}
          refreshKey={refreshKey}
          selected={selected}
          onSelect={setSelected}
        />
      </main>
      <Siren alerts={openHere} />
      <ThreatToasts items={notifier.toasts} onShow={showThreat} onDismiss={notifier.dismiss} />
    </div>
  );
}
