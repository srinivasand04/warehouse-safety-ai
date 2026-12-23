import { useEffect, useState } from "react";
import { api, type AlertQuery } from "../api";
import { clock, describeAlert, metrics } from "../format";
import type { AlertPage, AlertStatus, Severity } from "../types";

const PAGE_SIZE = 15;

interface Props {
  cameraId?: string;
  refreshKey: number; // changes when alerts change -> reload
  selected?: string | null;
  onSelect?: (alertId: string) => void;
  load?: (q: AlertQuery) => Promise<AlertPage>; // injectable for tests
}

export function HistoryTable({ cameraId, refreshKey, selected, onSelect, load = api.alerts }: Props) {
  const [severity, setSeverity] = useState<Severity | "">("");
  const [status, setStatus] = useState<AlertStatus | "">("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<AlertPage | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    load({
      camera_id: cameraId,
      severity: severity || undefined,
      status: status || undefined,
      limit: PAGE_SIZE,
      offset,
    })
      .then((p) => !cancelled && (setPage(p), setError(null)))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [cameraId, severity, status, offset, refreshKey, load]);

  const total = page?.total ?? 0;
  return (
    <section className="panel history">
      <div className="history-head">
        <h2>Alert history</h2>
        <label>
          Severity{" "}
          <select
            value={severity}
            onChange={(e) => (setSeverity(e.target.value as Severity | ""), setOffset(0))}
          >
            <option value="">all</option>
            <option value="CRITICAL">critical</option>
            <option value="WARNING">warning</option>
          </select>
        </label>
        <label>
          Status{" "}
          <select
            value={status}
            onChange={(e) => (setStatus(e.target.value as AlertStatus | ""), setOffset(0))}
          >
            <option value="">all</option>
            <option value="open">open</option>
            <option value="closed">closed</option>
          </select>
        </label>
      </div>
      {error && <p className="error">Could not load alerts: {error}</p>}
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Opened</th>
            <th>Severity</th>
            <th>What</th>
            <th>Closest</th>
            <th>Video t</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {page?.items.map((a) => (
            <tr
              key={a.alert_id}
              className={`sev-${a.severity.toLowerCase()} ${selected === a.alert_id ? "selected" : ""}`}
              onClick={() => onSelect?.(a.alert_id)}
            >
              <td>{a.seq}</td>
              <td>{clock(a.opened_at)}</td>
              <td>
                <span className="badge">{a.severity}</span>
              </td>
              <td title={a.reasons.join("; ")}>{describeAlert(a)}</td>
              <td>{metrics(a) || "-"}</td>
              <td>
                {a.start_t.toFixed(1)}–{a.end_t.toFixed(1)} s
              </td>
              <td className={`status-${a.status}`}>{a.status}</td>
            </tr>
          ))}
          {page && page.items.length === 0 && (
            <tr>
              <td colSpan={7} className="empty">
                No alerts match.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      <div className="pager">
        <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
          ‹ Newer
        </button>
        <span>
          {total === 0 ? 0 : offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
        </span>
        <button
          disabled={offset + PAGE_SIZE >= total}
          onClick={() => setOffset(offset + PAGE_SIZE)}
        >
          Older ›
        </button>
      </div>
    </section>
  );
}
