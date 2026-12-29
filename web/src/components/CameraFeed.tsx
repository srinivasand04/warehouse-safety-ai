import { useEffect, useRef } from "react";
import { api } from "../api";
import { trackSeverity } from "../liveState";
import { projectPoint, projectPolygon } from "../projection";
import type { Alert, CameraMap, TrackFrame } from "../types";

interface Props {
  camera: CameraMap | null;
  frame: TrackFrame | null;
  alerts: Alert[];
  moving: boolean; // frames keep coming (live or replay); false = paused
  speed: number;
  large?: boolean; // the main view: also draws the danger areas and predicted paths
}

const MAX_DRIFT_S = 0.3;
const STALL_MS = 600;

/** The camera picture, kept in step with the positions, with a box around every detection. */
export function CameraFeed({ camera, frame, alerts, moving, speed, large = false }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const t = frame?.t;

  useEffect(() => {
    const v = video.current;
    if (!v || t === undefined) return;
    if (Math.abs(v.currentTime - t) > (moving ? MAX_DRIFT_S : 0.02)) v.currentTime = t;
    if (!moving) {
      v.pause();
      return;
    }
    v.playbackRate = speed;
    v.play().catch(() => undefined); // interrupted by the next seek or pause: harmless
    const stalled = setTimeout(() => v.pause(), STALL_MS); // the stream ended
    return () => clearTimeout(stalled);
  }, [t, moving, speed, camera?.camera_id]);

  if (!camera?.has_video) {
    return (
      <section className="panel cctv">
        <h2>Camera video</h2>
        <p className="empty">
          {camera ? "None: this scenario has positions only. Choose a camera with video." : "No camera."}
        </p>
      </section>
    );
  }
  const [w, h] = [camera.pose?.frame_width_px ?? 1920, camera.pose?.frame_height_px ?? 1080];
  const severity = trackSeverity(alerts);
  const pose = large ? camera.pose : null;
  const objects = frame?.objects ?? [];
  const line = (pts: ([number, number] | null)[]) =>
    pts.flatMap((p) => (p ? [`${p[0].toFixed(1)},${p[1].toFixed(1)}`] : [])).join(" ");
  return (
    <section className={large ? "cctv cctv-large" : "panel cctv"}>
      {!large && <h2>Camera video</h2>}
      <div className="cctv-frame" style={{ aspectRatio: `${w} / ${h}` }}>
        <video ref={video} src={api.videoUrl(camera.camera_id)} muted playsInline preload="auto" />
        <svg viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
          {pose &&
            camera.zones.map((z) => (
              <polygon key={z.name} className="video-zone" points={line(projectPolygon(pose, z.polygon_m))} />
            ))}
          {pose &&
            objects.map((o) => {
              const path = [[o.x_m, o.y_m] as [number, number], ...(o.future ?? [])];
              if (o.operator || path.length < 2 || (o.speed ?? 0) < 0.3) return null;
              const sev = severity.get(o.track_id)?.toLowerCase() ?? "calm";
              return (
                <polyline
                  key={o.track_id}
                  className={`video-path video-path-${sev}`}
                  points={line(path.map(([x, y]) => projectPoint(pose, x, y)))}
                />
              );
            })}
          {objects.map((o) => {
            if (!o.box) return null;
            const [x1, y1, x2, y2] = o.box;
            const sev = severity.get(o.track_id);
            const kind = o.operator ? "operator" : o.cls === "forklift" ? "forklift" : "person";
            return (
              <g key={o.track_id} className={`det det-${kind} ${sev ? `det-${sev.toLowerCase()}` : ""}`}>
                <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
                <text x={x1} y={y1 - 10}>
                  {large && `${kind === "operator" ? "driver" : kind} `}#{o.track_id}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </section>
  );
}
