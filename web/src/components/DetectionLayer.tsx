import { trackSeverity } from "../liveState";
import { projectPoint, projectPolygon } from "../projection";
import type { Alert, CameraMap, TrackFrame } from "../types";

interface Props {
  camera: CameraMap;
  frame: TrackFrame | null;
  alerts: Alert[];
  size: [number, number]; // of the camera picture, px
  large: boolean; // also the danger areas and predicted paths
}

/** Everything drawn on top of a camera picture. */
export function DetectionLayer({ camera, frame, alerts, size: [w, h], large }: Props) {
  const severity = trackSeverity(alerts);
  const pose = large ? camera.pose : null;
  const objects = frame?.objects ?? [];
  const line = (pts: ([number, number] | null)[]) =>
    pts.flatMap((p) => (p ? [`${p[0].toFixed(1)},${p[1].toFixed(1)}`] : [])).join(" ");
  return (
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
  );
}
