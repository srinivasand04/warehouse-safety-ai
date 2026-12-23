import { api } from "../api";
import { trackSeverity } from "../liveState";
import type { Alert, CameraMap, TrackFrame } from "../types";

interface Props {
  camera: CameraMap | null;
  frame: TrackFrame | null;
  openAlerts: Alert[];
  selected?: string | null;
}

type Bounds = [number, number, number, number]; // x_min, x_max, y_min, y_max

const PAD_M = 1;
const SEV_COLOR = { WARNING: "#f5a300", CRITICAL: "#e0201b" } as const;

/** Bounds: configured view, else around the objects, else a 20 m square. */
export function mapBounds(camera: CameraMap | null, frame: TrackFrame | null): Bounds {
  if (camera?.view_bounds_m) return camera.view_bounds_m;
  const pts = frame?.objects ?? [];
  if (pts.length === 0) return [-10, 10, -10, 10];
  const xs = pts.map((p) => p.x_m);
  const ys = pts.map((p) => p.y_m);
  return [Math.min(...xs) - 5, Math.max(...xs) + 5, Math.min(...ys) - 5, Math.max(...ys) + 5];
}

/**
 * Top-down floor plan in meters. SVG user units = meters. World y points up but SVG y points
 * down, so everything is drawn at (x, -y). The plan image spans world -offset to size - offset.
 */
export function FloorMap({ camera, frame, openAlerts, selected }: Props) {
  const [x0, x1, y0, y1] = mapBounds(camera, frame);
  const viewBox = `${x0 - PAD_M} ${-y1 - PAD_M} ${x1 - x0 + 2 * PAD_M} ${y1 - y0 + 2 * PAD_M}`;
  const camAlerts = openAlerts.filter((a) => !camera || a.camera_id === camera.camera_id);
  const sevByTrack = trackSeverity(camAlerts);
  const objects = frame?.objects ?? [];
  const byId = new Map(objects.map((o) => [o.track_id, o]));

  const img =
    camera?.has_image && camera.scale_px_per_m && camera.offset_m && camera.image_width_px
      ? {
          x: -camera.offset_m[0],
          y: camera.offset_m[1] - (camera.image_height_px ?? 0) / camera.scale_px_per_m,
          w: camera.image_width_px / camera.scale_px_per_m,
          h: (camera.image_height_px ?? 0) / camera.scale_px_per_m,
        }
      : null;

  return (
    <section className="panel map">
      <h2>
        Floor map {camera && <small>{camera.camera_id}</small>}
        {frame && <small className="map-t">t={frame.t.toFixed(1)}s · {objects.length} objects</small>}
      </h2>
      {camera?.expected && (
        <p className="expected" role="note">
          <strong>What should happen:</strong> {camera.expected}
        </p>
      )}
      <svg viewBox={viewBox} role="img" aria-label="floor map" preserveAspectRatio="xMidYMid meet">
        <defs>
          <pattern id="grid" width="1" height="1" patternUnits="userSpaceOnUse">
            <path d="M 1 0 L 0 0 0 1" fill="none" stroke="#2a3340" strokeWidth="0.03" />
          </pattern>
        </defs>
        <rect x={x0 - PAD_M} y={-y1 - PAD_M} width={x1 - x0 + 2 * PAD_M} height={y1 - y0 + 2 * PAD_M} fill="url(#grid)" />
        {img && camera && (
          <image
            href={api.mapImageUrl(camera.camera_id)}
            x={img.x}
            y={img.y}
            width={img.w}
            height={img.h}
            opacity={0.55}
            preserveAspectRatio="none"
          />
        )}
        {camera?.zones.map((z) => (
          <g key={z.name} className="zone">
            <polygon points={z.polygon_m.map(([x, y]) => `${x},${-y}`).join(" ")} />
            <text x={z.polygon_m[0][0] + 0.2} y={-z.polygon_m[0][1] - 0.3} fontSize="0.55">
              {z.name}
            </text>
          </g>
        ))}
        {camAlerts
          .filter((a) => a.kind === "collision")
          .map((a) => {
            const [fa, fb] = a.track_ids.map((id) => byId.get(id));
            if (!fa || !fb) return null;
            return (
              <line
                key={a.alert_id}
                className="alert-link"
                x1={fa.x_m}
                y1={-fa.y_m}
                x2={fb.x_m}
                y2={-fb.y_m}
                stroke={SEV_COLOR[a.severity]}
                strokeWidth={a.alert_id === selected ? 0.25 : 0.12}
              />
            );
          })}
        {objects.map((o) => {
          const sev = sevByTrack.get(o.track_id);
          const kind = o.operator ? "operator" : o.cls === "forklift" ? "forklift" : "person";
          const r = kind === "forklift" ? 0.6 : 0.3;
          const heading =
            o.vx !== null && o.vy !== null && (o.speed ?? 0) > 0.3
              ? { x2: o.x_m + o.vx, y2: -(o.y_m + o.vy) } // 1 s ahead
              : null;
          return (
            <g key={o.track_id} className={`obj obj-${kind}`} data-testid={`obj-${o.track_id}`}>
              {sev && <circle cx={o.x_m} cy={-o.y_m} r={r + 0.35} className={`halo halo-${sev.toLowerCase()}`} />}
              {o.future && kind !== "operator" && (o.speed ?? 0) > 0.3 && (
                <polyline
                  className="future"
                  data-testid={`future-${o.track_id}`}
                  points={[[o.x_m, o.y_m], ...o.future].map(([x, y]) => `${x},${-y}`).join(" ")}
                />
              )}
              {heading && <line x1={o.x_m} y1={-o.y_m} {...heading} className="heading" />}
              <circle cx={o.x_m} cy={-o.y_m} r={r} />
              <text x={o.x_m + r + 0.1} y={-o.y_m - r} fontSize="0.5">
                #{o.track_id}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="legend">
        <span className="lg lg-person">person</span>
        <span className="lg lg-forklift">forklift</span>
        <span className="lg lg-operator">operator</span>
        <span className="lg lg-zone">danger zone</span>
        {objects.some((o) => o.future) && <span className="lg lg-future">3 s forecast</span>}
      </div>
    </section>
  );
}
