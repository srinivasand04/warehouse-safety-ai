import { useState } from "react";
import type { CameraMap, TrackFrame } from "../types";
import { useLivePicture } from "../useLivePicture";
import { DetectionLayer } from "./DetectionLayer";
import type { Alert } from "../types";

interface Props {
  camera: CameraMap;
  frame: TrackFrame | null;
  alerts: Alert[];
  large: boolean;
}

/** The picture of a live camera, with the boxes of exactly that picture. */
export function LiveView({ camera, frame, alerts, large }: Props) {
  const { src, shown, onLoad, onError } = useLivePicture(camera, frame);
  const [size, setSize] = useState<[number, number]>([1920, 1080]);
  return (
    <section className={large ? "cctv cctv-large" : "panel cctv"}>
      {!large && <h2>Camera video</h2>}
      <div className="cctv-frame" style={{ aspectRatio: `${size[0]} / ${size[1]}` }}>
        {src && (
          <img
            src={src}
            alt="Live camera"
            onLoad={(e) => {
              const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
              if (w && h && (w !== size[0] || h !== size[1])) setSize([w, h]);
              onLoad();
            }}
            onError={onError}
          />
        )}
        {shown && <DetectionLayer camera={camera} frame={shown} alerts={alerts} size={size} large={large} />}
      </div>
    </section>
  );
}
