import type { CameraPose } from "./types";

type P3 = [number, number, number];
const NEAR_M = 0.3;

/** Floor meters -> position relative to the camera: right, down, ahead. */
function toCamera(pose: CameraPose, x: number, y: number): P3 {
  const [fx, fy, fz] = pose.forward;
  const flat = Math.hypot(fx, fy);
  const right: P3 = [fy / flat, -fx / flat, 0]; // the camera hangs level
  const down: P3 = [(fx * fz) / flat, (fy * fz) / flat, -flat];
  const d: P3 = [x - pose.position_m[0], y - pose.position_m[1], -pose.position_m[2]];
  const dot = (a: P3) => a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
  return [dot(right), dot(down), dot([fx, fy, fz])];
}

function toPixel(pose: CameraPose, [r, d, z]: P3): [number, number] {
  const f = pose.frame_height_px / 2 / Math.tan((pose.vertical_fov_deg * Math.PI) / 360);
  return [pose.frame_width_px / 2 + (f * r) / z, pose.frame_height_px / 2 + (f * d) / z];
}

/** Where a floor point appears in the video; null when it is behind the camera. */
export function projectPoint(pose: CameraPose, x: number, y: number): [number, number] | null {
  const p = toCamera(pose, x, y);
  return p[2] < NEAR_M ? null : toPixel(pose, p);
}

/** An area on the floor as seen in the video, cut off where it passes behind the camera. */
export function projectPolygon(pose: CameraPose, polygon: [number, number][]): [number, number][] {
  const pts = polygon.map(([x, y]) => toCamera(pose, x, y));
  const out: [number, number][] = [];
  pts.forEach((a, i) => {
    const b = pts[(i + 1) % pts.length];
    if (a[2] >= NEAR_M) out.push(toPixel(pose, a));
    if (a[2] >= NEAR_M !== b[2] >= NEAR_M) {
      const k = (NEAR_M - a[2]) / (b[2] - a[2]);
      out.push(toPixel(pose, [a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]), NEAR_M]));
    }
  });
  return out;
}
