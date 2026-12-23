import type { ConnectionStatus } from "../liveState";
import type { Stats } from "../types";

interface Props {
  stats: Stats | null;
  openNow: number;
  status: ConnectionStatus;
}

const STATUS_TEXT: Record<ConnectionStatus, string> = {
  open: "Live",
  connecting: "Connecting…",
  closed: "Disconnected",
};

export function StatsBar({ stats, openNow, status }: Props) {
  const tiles = [
    { label: "Open now", value: openNow, tone: openNow > 0 ? "alarm" : "calm" },
    { label: "Critical", value: stats?.by_severity.CRITICAL ?? 0, tone: "critical" },
    { label: "Warning", value: stats?.by_severity.WARNING ?? 0, tone: "warning" },
    { label: "Total alerts", value: stats?.total ?? 0, tone: "neutral" },
  ];
  return (
    <header className="stats-bar">
      <h1>Warehouse SafetyAI</h1>
      <div className="tiles">
        {tiles.map((t) => (
          <div key={t.label} className={`tile tile-${t.tone}`} aria-label={t.label}>
            <span className="tile-value">{t.value}</span>
            <span className="tile-label">{t.label}</span>
          </div>
        ))}
      </div>
      <span className={`conn conn-${status}`} role="status">
        <span className="conn-dot" /> {STATUS_TEXT[status]}
      </span>
    </header>
  );
}
