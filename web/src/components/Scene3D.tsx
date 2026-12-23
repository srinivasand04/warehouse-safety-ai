import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { describeAlert } from "../format";
import { WarehouseScene, type SceneOptions, type ViewName } from "../three/WarehouseScene";
import type { Alert, CameraMap, TrackFrame } from "../types";
import { mapBounds } from "./FloorMap";

export interface FocusRequest {
  ids: number[];
  n: number; // a new number repeats the request
}

interface Props {
  camera: CameraMap | null;
  frame: TrackFrame | null;
  recent: TrackFrame[];
  alerts: Alert[];
  focus: FocusRequest | null;
  onFail: () => void; // no WebGL in this browser
}

const VIEWS: [ViewName, string][] = [
  ["overview", "Overview"],
  ["top", "Top"],
  ["floor", "Floor level"],
  ["cctv", "CCTV"],
];
const OVERLAYS: [keyof SceneOptions, string][] = [
  ["forecast", "3 s forecast"],
  ["trails", "Trails"],
  ["zones", "Danger zones"],
  ["labels", "Labels"],
];

export default function Scene3D({ camera, frame, recent, alerts, focus, onFail }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<WarehouseScene | null>(null);
  const fail = useRef(onFail);
  fail.current = onFail;
  const [view, setView] = useState<ViewName | null>("overview");
  const [options, setOptions] = useState<SceneOptions>({ forecast: true, trails: false, zones: true, labels: true });
  const [auto, setAuto] = useState(true);
  const [selected, setSelected] = useState<number | null>(null);
  const [follow, setFollow] = useState(false);

  useEffect(() => {
    try {
      scene.current = new WarehouseScene(host.current!, setSelected, () => setView(null));
    } catch (e) {
      console.warn("3D view not available", e);
      fail.current();
      return;
    }
    return () => {
      scene.current?.dispose();
      scene.current = null;
    };
  }, []);

  // Without configured bounds the hall is sized once, around the first frame.
  const ready = camera?.view_bounds_m || frame ? (camera?.camera_id ?? frame?.camera_id ?? "") : "";
  useEffect(() => {
    scene.current?.setCamera(camera, mapBounds(camera, frame), camera?.has_image ? api.mapImageUrl(camera.camera_id) : null);
    scene.current?.setView("overview");
    setView("overview");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera, ready]);

  useEffect(() => scene.current?.setOptions(options), [options]);
  useEffect(() => scene.current?.setFrame({ frame, recent, alerts }), [frame, recent, alerts, camera]);
  useEffect(() => scene.current?.select(selected, follow), [selected, follow]);

  const run = `${frame?.camera_id}/${frame?.run_id}`;
  useEffect(() => {
    setSelected(null);
    setFollow(false);
  }, [run]);

  const go = (name: ViewName) => {
    setFollow(false);
    setView(name);
    scene.current?.setView(name);
  };

  // Fly to a new critical threat, once per alert.
  const threat = alerts.find((a) => a.severity === "CRITICAL") ?? null;
  const threatKey = threat ? threat.track_ids.join("-") : "";
  useEffect(() => {
    if (!auto || !threat) return;
    setFollow(false);
    setView(null);
    scene.current?.focus(threat.track_ids);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threatKey, auto]);

  useEffect(() => {
    if (!focus) return;
    setFollow(false);
    setView(null);
    setSelected(focus.ids[0] ?? null);
    scene.current?.focus(focus.ids);
  }, [focus]);

  const picked = frame?.objects.find((o) => o.track_id === selected) ?? null;
  const pickedAlert = alerts.find((a) => selected !== null && a.track_ids.includes(selected));

  return (
    <>
      <div className="scene-tools">
        <div className="btn-group" role="group" aria-label="View">
          {VIEWS.map(([name, text]) => (
            <button
              key={name}
              aria-pressed={view === name}
              disabled={name === "cctv" && !camera?.pose}
              onClick={() => go(name)}
            >
              {text}
            </button>
          ))}
        </div>
        {OVERLAYS.map(([key, text]) => (
          <label key={key}>
            <input
              type="checkbox"
              checked={options[key]}
              onChange={(e) => setOptions({ ...options, [key]: e.target.checked })}
            />
            {text}
          </label>
        ))}
        <label title="Move the camera to every new critical alert">
          <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
          Auto-zoom to threats
        </label>
      </div>
      <div className="scene-wrap">
        <div ref={host} className="scene" role="img" aria-label="3D warehouse view" />
        {threat && <div className="threat-banner">⚠ {describeAlert(threat)}</div>}
        {picked && (
          <div className="inspect">
            <strong>
              {picked.operator ? "Driver" : picked.cls === "forklift" ? "Forklift" : "Person"} #{picked.track_id}
            </strong>
            <span>{(picked.speed ?? 0).toFixed(1)} m/s</span>
            <span>
              x {picked.x_m.toFixed(1)} m, y {picked.y_m.toFixed(1)} m
            </span>
            <span className={pickedAlert ? `text-${pickedAlert.severity.toLowerCase()}` : ""}>
              {pickedAlert ? pickedAlert.reasons.join("; ") : "No alert"}
            </span>
            <button aria-pressed={follow} onClick={() => setFollow(!follow)}>
              {follow ? "Following" : "Follow"}
            </button>
          </div>
        )}
        <p className="scene-hint">Drag to turn · wheel to zoom · right-drag to move · click a figure</p>
      </div>
    </>
  );
}
