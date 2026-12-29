import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { checkCamera, compareAlerts, type CheckDeps } from "./appCheck";
import { CheckPanel } from "./components/CheckPanel";
import { makeAlert, makeFrame } from "./test/fixtures";
import type { CameraMap, ExpectedAlert, Incident } from "./types";

const want: ExpectedAlert = { source: "rule", kind: "collision", severity: "CRITICAL", track_ids: [3, 7] };
const camera = { camera_id: "cam1", can_play: true, expected_alerts: [want], zones: [] } as unknown as CameraMap;
const right = makeAlert({ severity: "CRITICAL", status: "closed" });

function deps(over: Partial<CheckDeps> = {}): CheckDeps {
  let t = 0;
  return {
    play: async () => ({ camera_id: "cam1", run_id: "r1", duration_s: 5 }),
    alerts: async () => [right],
    incidents: async () => [{ run_id: "r1" } as Incident],
    frame: () => makeFrame(),
    sleep: async (ms) => void (t += ms),
    now: () => t,
    ...over,
  };
}
const run = (over: Partial<CheckDeps> = {}, cam = camera) => checkCamera(cam, deps(over), () => false);

describe("checkCamera", () => {
  it("passes only when the alerts are exactly right", async () => {
    expect(await run()).toEqual({ status: "pass", detail: "critical collision #3+#7" });
    expect((await run({ alerts: async () => [] }))!.detail).toMatch(/^missing: critical collision/);
    expect((await run({}, { ...camera, expected_alerts: [] }))!.detail).toMatch(/^not expected: critical/);
    expect((await run({ alerts: async () => [makeAlert({ severity: "WARNING", status: "closed" })] }))!.status).toBe("fail");
  });

  it("notices every broken part of the way", async () => {
    expect((await run({ frame: () => null }))!.detail).toMatch(/live stream/);
    expect((await run({ frame: () => makeFrame(1, { run_id: "old" }) }))!.detail).toMatch(/live stream/);
    expect((await run({ alerts: async () => [{ ...right, status: "open" }] }))!.detail).toMatch(/stayed open/);
    expect((await run({ incidents: async () => [] }))!.detail).toMatch(/notifier/);
    expect((await run({ play: () => Promise.reject(new Error("503")) }))!.detail).toBe("503");
  });

  it("can be stopped", async () => {
    expect(await checkCamera(camera, deps(), () => true)).toBeNull();
  });
});

it("compares forecasts by pair only, since their severity may differ", () => {
  const f: ExpectedAlert = { source: "forecast", kind: "collision", severity: null, track_ids: [3, 7] };
  const r = compareAlerts([f], [makeAlert({ source: "forecast", severity: "WARNING" })]);
  expect([r.missing, r.extra]).toEqual([[], []]);
});

it("CheckPanel reports failures and can repeat them", async () => {
  const onStart = vi.fn();
  const props = { cameras: [camera], running: false, onStart, onStop: vi.fn() };
  const ok = [{ name: "Database", ok: true, detail: "answers" }];
  const { rerender } = render(
    <CheckPanel {...props} system={ok} results={{ cam1: { status: "fail", detail: "missing: x" } }} />,
  );
  expect(screen.getByRole("status")).toHaveTextContent("1 check(s) failed");
  await userEvent.click(screen.getByRole("button", { name: "Repeat failed" }));
  expect(onStart).toHaveBeenCalledWith([camera]);
  rerender(<CheckPanel {...props} system={ok} results={{ cam1: { status: "pass", detail: "" } }} />);
  expect(screen.getByRole("status")).toHaveTextContent("Everything works: 1 of 1");
  rerender(<CheckPanel {...props} system={[{ ...ok[0], ok: false }]} results={{ cam1: { status: "pass", detail: "" } }} />);
  expect(screen.getByRole("status")).toHaveTextContent("1 check(s) failed"); // a broken part counts too
});
