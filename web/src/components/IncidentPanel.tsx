import { useEffect, useState } from "react";
import { clock, describeAlert } from "../format";
import type { Incident } from "../types";

function wait(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** One line: what is happening with this incident right now. */
export function incidentStatus(i: Incident, now: number): { text: string; tone: "ok" | "wait" | "bad" } {
  if (i.acked_at) {
    return { text: `${i.acked_by} is on it, after ${wait(Date.parse(i.acked_at) - Date.parse(i.created_at))}`, tone: "ok" };
  }
  if (i.channel === "log") return { text: "Nobody was told: only logged", tone: "bad" };
  if (i.manager_sent_at) return { text: `Nobody answered. Manager told at ${clock(i.manager_sent_at)}`, tone: "bad" };
  const left = Date.parse(i.escalate_at) - now;
  if (left < -60_000) return { text: "Nobody answered", tone: "bad" };
  const told = i.supervisor_sent_at ? `Supervisor told at ${clock(i.supervisor_sent_at)}` : "Telling the supervisor…";
  return { text: `${told}. Manager in ${wait(left)}`, tone: "wait" };
}

interface Props {
  incidents: Incident[];
  onAcknowledge: (id: number) => Promise<void>;
}

/** Who was told about a critical alert, and who answered. */
export function IncidentPanel({ incidents, onAcknowledge }: Props) {
  const [now, setNow] = useState(() => Date.now());
  const [failed, setFailed] = useState<number | null>(null);
  const waiting = incidents.some((i) => !i.acked_at);

  useEffect(() => {
    if (!waiting) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [waiting]);

  const acknowledge = (id: number) => {
    setFailed(null);
    onAcknowledge(id).catch((e) => {
      console.warn("acknowledge", e);
      setFailed(id);
    });
  };

  return (
    <section className="panel incidents">
      <h2>Who was told</h2>
      {incidents[0]?.channel === "log" && (
        <p className="setup-note">Telegram is not set up yet, so no phone gets a message.</p>
      )}
      {incidents.length === 0 ? (
        <p className="empty">Nobody. Only critical alerts are sent.</p>
      ) : (
        <ul>
          {incidents.slice(0, 5).map((i) => {
            const status = incidentStatus(i, Math.max(now, Date.parse(i.created_at)));
            return (
              <li key={i.id} className={`incident incident-${status.tone}`}>
                <div>
                  <strong>{describeAlert(i)}</strong>
                  <span>{status.text}</span>
                  {i.error && !i.acked_at && <span className="text-critical">Not delivered yet: {i.error}</span>}
                  {failed === i.id && <span className="text-critical">That did not work. Try again.</span>}
                </div>
                {!i.acked_at && <button onClick={() => acknowledge(i.id)}>I'm on it</button>}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
