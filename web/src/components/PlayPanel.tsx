import { useEffect, useState } from "react";
import { api } from "../api";
import type { CameraMap, TrackFrame } from "../types";

const START_TIMEOUT_MS = 30_000; // a busy PC can need 10 s

/** "Sim_NearMiss" -> "Near miss (simulated)", so nobody has to know the camera ids. */
export function cameraLabel(id: string): string {
  if (id.startsWith("Staged_")) return `${cameraLabel(`Sim_${id.slice(7)}`).replace("(simulated)", "(video, staged)")}`;
  if (id === "Live_Camera") return "Live camera";
  if (id.startsWith("Camera_")) return `${id.replace("_", " ")} (video)`;
  if (!id.startsWith("Sim_")) return id;
  const words = id.slice(4).replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return `${words[0].toUpperCase()}${words.slice(1)} (simulated)`;
}

interface Props {
  camera: CameraMap;
  frame: TrackFrame | null;
  onPlay: () => void;
}

/** Starts the recorded run of the chosen camera; it then arrives like any live stream.
 *  Give it a `key` per camera, so that a pending start never shows on another one. */
export function PlayPanel({ camera, frame, onPlay }: Props) {
  const [waitingFor, setWaitingFor] = useState<string | null>(null); // "" = request on its way
  const [error, setError] = useState(false);
  const id = camera.camera_id;

  const arrived = waitingFor !== null && waitingFor !== "" && frame?.run_id === waitingFor;
  useEffect(() => {
    if (arrived) setWaitingFor(null);
  }, [arrived]);

  useEffect(() => {
    if (waitingFor === null) return;
    const t = setTimeout(() => {
      setWaitingFor(null);
      setError(true);
    }, START_TIMEOUT_MS);
    return () => clearTimeout(t);
  }, [waitingFor]);

  const play = () => {
    setError(false);
    setWaitingFor("");
    onPlay();
    api
      .play(id)
      .then((run) => setWaitingFor(run.run_id))
      .catch((e) => {
        console.warn("play", e);
        setWaitingFor(null);
        setError(true);
      });
  };

  return (
    <div className="play">
      <button className="play-btn" onClick={play} disabled={waitingFor !== null}>
        {waitingFor !== null ? "Starting…" : frame ? "↻ Play again" : "▶ Play"}
      </button>
      <span role="status" className={error ? "text-critical" : "muted"}>
        {error
          ? "It did not start. Check that the API is running, then try again."
          : !frame && `Press Play to watch: ${cameraLabel(id)}`}
      </span>
    </div>
  );
}
