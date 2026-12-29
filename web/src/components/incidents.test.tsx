import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { makeAlert } from "../test/fixtures";
import type { Incident } from "../types";
import { IncidentPanel, incidentStatus } from "./IncidentPanel";
import { Siren } from "./Siren";

const T0 = Date.parse("2026-12-24T10:00:00Z");
const at = (s: number) => new Date(T0 + s * 1000).toISOString();

const make = (over: Partial<Incident> = {}): Incident => ({
  id: 7, alert_id: "a", camera_id: "cam1", run_id: "r1", kind: "collision", track_ids: [1, 2], zone: null,
  created_at: at(0), channel: "telegram", supervisor_sent_at: at(1), manager_sent_at: null, error: null,
  acked_at: null, acked_by: null, escalate_at: at(120), ...over,
});

describe("incidentStatus", () => {
  it("counts down, escalates and shows who answered", () => {
    expect(incidentStatus(make(), T0 + 30_000).text).toMatch(/^Supervisor told at .*\. Manager in 1:30$/);
    expect(incidentStatus(make({ supervisor_sent_at: null }), T0).text).toMatch(/^Telling the supervisor/);
    expect(incidentStatus(make({ manager_sent_at: at(120) }), T0).tone).toBe("bad");
    expect(incidentStatus(make({ acked_at: at(12), acked_by: "Sam" }), T0)).toEqual({ text: "Sam is on it, after 0:12", tone: "ok" });
    expect(incidentStatus(make(), T0 + 3_600_000).text).toBe("Nobody answered"); // the service was off
  });
});

describe("IncidentPanel", () => {
  it("lets somebody answer, and says when that fails", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const ack = vi.fn().mockRejectedValueOnce(new Error("503")).mockResolvedValueOnce(undefined);
    render(<IncidentPanel incidents={[make()]} onAcknowledge={ack} />);
    await userEvent.click(screen.getByRole("button", { name: "I'm on it" }));
    expect(ack).toHaveBeenCalledWith(7);
    expect(await screen.findByText(/did not work/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button"));
    expect(screen.queryByText(/did not work/)).not.toBeInTheDocument();
  });

  it("is honest when Telegram is not set up or a message fails", () => {
    render(<IncidentPanel incidents={[make({ channel: "log", error: "sendPhoto: chat not found" })]} onAcknowledge={vi.fn()} />);
    expect(screen.getByText(/no phone gets a message/)).toBeInTheDocument();
    expect(screen.getByText(/Nobody was told/)).toBeInTheDocument();
    expect(screen.queryByText(/Supervisor told/)).not.toBeInTheDocument();
    expect(screen.getByText(/chat not found/)).toBeInTheDocument();
  });

  it("has no button once answered", () => {
    render(<IncidentPanel incidents={[make({ acked_at: at(5), acked_by: "Sam" })]} onAcknowledge={vi.fn()} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});

describe("Siren", () => {
  it("sounds for critical alerts only", () => {
    const { rerender } = render(<Siren alerts={[makeAlert({ severity: "WARNING" })]} />);
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    rerender(<Siren alerts={[makeAlert({ severity: "CRITICAL" })]} />);
    expect(screen.getByRole("status")).toHaveTextContent("simulated");
  });
});
