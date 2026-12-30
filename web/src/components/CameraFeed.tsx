import { useEffect, useRef } from "react";
import { api } from "../api";
import type { Alert, CameraMap, TrackFrame } from "../types";
import { DetectionLayer } from "./DetectionLayer";
import { LiveView } from "./LiveView";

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

  if (camera?.live) {
    return <LiveView key={camera.camera_id} camera={camera} frame={frame} alerts={alerts} large={large} />;
  }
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
  const size: [number, number] = [camera.pose?.frame_width_px ?? 1920, camera.pose?.frame_height_px ?? 1080];
  return (
    <section className={large ? "cctv cctv-large" : "panel cctv"}>
      {!large && <h2>Camera video</h2>}
      <div className="cctv-frame" style={{ aspectRatio: `${size[0]} / ${size[1]}` }}>
        <video ref={video} src={api.videoUrl(camera.camera_id)} muted playsInline preload="auto" />
        <DetectionLayer camera={camera} frame={frame} alerts={alerts} size={size} large={large} />
      </div>
    </section>
  );
}
