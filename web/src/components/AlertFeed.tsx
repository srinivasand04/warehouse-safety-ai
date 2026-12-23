import { describeAlert, metrics } from "../format";
import type { FeedItem } from "../liveState";

const EVENT_TEXT = { opened: "New", escalated: "Escalated", closed: "Cleared" } as const;

interface Props {
  items: FeedItem[];
  selected?: string | null;
  onSelect?: (alertId: string) => void;
}

/** Live alert events, newest first, colored by severity. */
export function AlertFeed({ items, selected, onSelect }: Props) {
  return (
    <section className="panel feed">
      <h2>Live alerts</h2>
      {items.length === 0 ? (
        <p className="empty">No alerts yet. Waiting for events…</p>
      ) : (
        <ul>
          {items.map(({ key, event, alert }) => (
            <li
              key={key}
              className={[
                "feed-item",
                `sev-${event.severity.toLowerCase()}`,
                `ev-${event.event}`,
                selected === alert.alert_id ? "selected" : "",
              ].join(" ")}
              onClick={() => onSelect?.(alert.alert_id)}
            >
              <div className="feed-top">
                <span className="badge">{event.severity}</span>
                <span className="feed-event">{EVENT_TEXT[event.event]}</span>
                {alert.source === "forecast" && (
                  <span className="badge badge-forecast" title={`looks ${alert.horizon_s} s ahead`}>
                    forecast
                  </span>
                )}
                <span className="feed-time">t={event.t.toFixed(1)}s</span>
              </div>
              <div className="feed-what">{describeAlert(alert)}</div>
              <div className="feed-why">
                {alert.reasons.join("; ")}
                {metrics(alert) && <span className="feed-metrics"> · {metrics(alert)}</span>}
              </div>
              <div className="feed-cam">
                {alert.camera_id} · #{alert.seq}
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
