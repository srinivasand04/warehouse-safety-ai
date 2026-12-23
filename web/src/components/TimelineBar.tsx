import type { Timeline } from "../timeline";

/** Pause, rewind and replay of the current run; "Live" jumps back to now. */
export function TimelineBar({ timeline: tl }: { timeline: Timeline }) {
  const now = tl.frame?.t ?? 0;
  const empty = tl.frame === null;
  return (
    <div className="timeline">
      <button onClick={tl.toggle} disabled={empty} aria-label={tl.playing ? "Pause" : "Play"}>
        {tl.playing ? "❚❚" : "▶"}
      </button>
      <span className="mono">{now.toFixed(1)} s</span>
      <input
        type="range"
        aria-label="Timeline"
        min={tl.start}
        max={Math.max(tl.end, tl.start + 0.1)}
        step={0.05}
        value={now}
        disabled={empty}
        onChange={(e) => tl.seek(Number(e.target.value))}
      />
      <span className="mono">{tl.end.toFixed(1)} s</span>
      <select
        aria-label="Replay speed"
        value={tl.speed}
        disabled={tl.live}
        onChange={(e) => tl.setSpeed(Number(e.target.value))}
      >
        {[0.25, 0.5, 1, 2].map((s) => (
          <option key={s} value={s}>
            {s}×
          </option>
        ))}
      </select>
      <button className={`live-btn ${tl.live ? "active" : ""}`} onClick={tl.goLive} aria-pressed={tl.live}>
        Live
      </button>
    </div>
  );
}
