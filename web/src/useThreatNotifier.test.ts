import { act, renderHook } from "@testing-library/react";
import type { FeedItem } from "./liveState";
import { makeUpdate } from "./test/fixtures";
import { TOAST_MS, useThreatNotifier } from "./useThreatNotifier";

const item = (event: "opened" | "escalated" | "closed", severity: "WARNING" | "CRITICAL", id = "a1"): FeedItem => {
  const u = makeUpdate(event, { severity, alert_id: id });
  return { key: u.event.event_id, event: u.event, alert: u.alert, receivedAt: Date.now() };
};
const run = () => renderHook(({ feed }) => useThreatNotifier(feed), { initialProps: { feed: [] as FeedItem[] } });

describe("useThreatNotifier", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("pops up for critical news only, once per alert, until it is cleared", () => {
    const h = run();
    const warning = item("opened", "WARNING");
    h.rerender({ feed: [warning] });
    expect(h.result.current.toasts).toHaveLength(0);
    const critical = item("escalated", "CRITICAL");
    h.rerender({ feed: [critical, warning] });
    expect(h.result.current.toasts.map((t) => t.key)).toEqual([critical.key]);
    h.rerender({ feed: [item("closed", "CRITICAL"), critical, warning] });
    expect(h.result.current.toasts).toHaveLength(0);
  });

  it("removes a pop-up after a while and does not bring a dismissed one back", () => {
    vi.useFakeTimers();
    const h = run();
    const [a, b] = [item("opened", "CRITICAL", "a"), item("opened", "CRITICAL", "b")];
    h.rerender({ feed: [a] });
    act(() => h.result.current.dismiss(a.key));
    h.rerender({ feed: [b, a] });
    expect(h.result.current.toasts.map((t) => t.key)).toEqual([b.key]);
    act(() => void vi.advanceTimersByTime(TOAST_MS + 100));
    expect(h.result.current.toasts).toHaveLength(0);
  });

  it("sends a desktop notification only after permission", async () => {
    const sent = vi.fn();
    class Fake {
      static permission = "default";
      static requestPermission = vi.fn().mockResolvedValue("granted");
      constructor(title: string) {
        sent(title);
      }
    }
    vi.stubGlobal("Notification", Fake);
    const h = run();
    const first = item("opened", "CRITICAL", "a");
    h.rerender({ feed: [first] });
    expect(sent).not.toHaveBeenCalled();
    await act(() => h.result.current.toggleDesktop());
    h.rerender({ feed: [item("opened", "CRITICAL", "b"), first] });
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent).toHaveBeenCalledWith("Critical: Forklift #3 ↔ person #7");
  });
});
