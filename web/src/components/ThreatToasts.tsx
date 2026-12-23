import { describeAlert, metrics } from "../format";
import type { FeedItem } from "../liveState";

interface Props {
  items: FeedItem[];
  onShow: (item: FeedItem) => void;
  onDismiss: (key: string) => void;
}

/** Pop-ups for new critical alerts. */
export function ThreatToasts({ items, onShow, onDismiss }: Props) {
  return (
    <div className="toasts" role="alert">
      {items.map((f) => (
        <div key={f.key} className="toast">
          <div>
            <strong>{f.alert.source === "forecast" ? "Collision predicted" : "Critical"}</strong>{" "}
            {describeAlert(f.alert)}
            <small>
              {f.alert.camera_id}
              {metrics(f.alert) && ` · ${metrics(f.alert)}`}
            </small>
          </div>
          <button onClick={() => onShow(f)}>Show</button>
          <button className="ghost" aria-label="Dismiss" onClick={() => onDismiss(f.key)}>
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
