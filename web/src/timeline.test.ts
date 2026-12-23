import { act, renderHook } from "@testing-library/react";
import type { FeedItem } from "./liveState";
import { makeFrame, makeUpdate } from "./test/fixtures";
import { alertsAt, indexAt, MAX_FRAMES, pushFrame, recentFrames, useTimeline } from "./timeline";
import type { AlertUpdateMessage, TrackFrame } from "./types";

const record = (n: number) =>
  Array.from({ length: n }, (_, i) => makeFrame(i)).reduce<TrackFrame[]>(pushFrame, []);

const item = (u: AlertUpdateMessage, t: number, key: string): FeedItem => ({
  key,
  event: { ...u.event, t, event_id: key },
  alert: u.alert,
  receivedAt: 0,
});

describe("recording", () => {
  it("keeps one run, in order, with a limit", () => {
    const b = record(5);
    expect(b).toHaveLength(5);
    expect(pushFrame(b, makeFrame(2))).toBe(b); // late frame
    expect(pushFrame(b, makeFrame(0, { run_id: "r2" }))).toHaveLength(1);
    const full = Array.from({ length: MAX_FRAMES }, (_, i) => makeFrame(i));
    expect(pushFrame(full, makeFrame(MAX_FRAMES))).toHaveLength(MAX_FRAMES);
  });

  it("finds the frame at a time", () => {
    const b = record(5); // t = 0 .. 0.4
    expect([-1, 0, 0.25, 9].map((t) => indexAt(b, t))).toEqual([0, 0, 2, 4]);
    expect(indexAt([], 1)).toBe(0);
  });

  it("thins the trail and limits it to the last seconds", () => {
    const trail = recentFrames(record(100), 99); // 10 frames/s
    expect(trail).toHaveLength(21);
    expect(trail[0].frame).toBe(99);
  });
});

describe("alertsAt", () => {
  const feed = [
    item(makeUpdate("closed", { severity: "CRITICAL" }), 3, "c"),
    item(makeUpdate("escalated", { severity: "CRITICAL" }), 2, "b"),
    item(makeUpdate("opened", { severity: "WARNING" }), 1, "a"),
  ];

  it("rebuilds what was open at each moment", () => {
    const at = (t: number) => alertsAt(feed, "r1", t).map((a) => [a.severity, a.status]);
    expect(at(0.5)).toEqual([]);
    expect(at(1.5)).toEqual([["WARNING", "open"]]);
    expect(at(2.5)).toEqual([["CRITICAL", "open"]]);
    expect(at(3)).toEqual([]);
  });

  it("ignores other runs", () => expect(alertsAt(feed, "r2", 2.5)).toEqual([]));
});

describe("useTimeline", () => {
  const start = () => {
    const h = renderHook(({ f }) => useTimeline(f), { initialProps: { f: makeFrame(0) } });
    for (let i = 1; i <= 20; i++) h.rerender({ f: makeFrame(i) });
    return h;
  };

  it("holds the picture on pause while the stream goes on, then returns to live", () => {
    const h = start();
    act(() => h.result.current.toggle());
    h.rerender({ f: makeFrame(21) });
    expect(h.result.current).toMatchObject({ live: false, playing: false, end: 2.1 });
    expect(h.result.current.frame!.frame).toBe(20);
    act(() => h.result.current.goLive());
    expect(h.result.current.live).toBe(true);
    expect(h.result.current.frame!.frame).toBe(21);
  });

  it("rewinds, replays and becomes live again at the end", () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "performance"] });
    try {
      const h = start();
      act(() => h.result.current.seek(1));
      expect(h.result.current.frame!.frame).toBe(10);
      act(() => h.result.current.toggle());
      act(() => void vi.advanceTimersByTime(520));
      expect(h.result.current.frame!.frame).toBe(15);
      act(() => void vi.advanceTimersByTime(1000));
      expect(h.result.current.live).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("goes live when a new run starts", () => {
    const h = start();
    act(() => h.result.current.seek(1));
    h.rerender({ f: makeFrame(0, { run_id: "r2" }) });
    expect(h.result.current).toMatchObject({ live: true, start: 0, end: 0 });
  });
});
