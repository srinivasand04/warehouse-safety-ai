import { FEED_LIMIT, initialLiveState, liveReducer, trackSeverity, type LiveState } from "./liveState";
import { makeAlert, makeFrame, makeUpdate } from "./test/fixtures";
import type { LiveMessage } from "./types";

const apply = (state: LiveState, ...msgs: LiveMessage[]) =>
  msgs.reduce((s, msg) => liveReducer(s, { type: "message", msg, now: 0 }), state);

describe("liveReducer", () => {
  it("loads a snapshot", () => {
    const s = apply(initialLiveState, {
      type: "snapshot",
      frames: [makeFrame(5)],
      open_alerts: [makeAlert()],
    });
    expect(s.frames.cam1.frame).toBe(5);
    expect(Object.keys(s.openAlerts)).toEqual(["cam1:r1:1"]);
  });

  it("tracks open alerts through their lifecycle and keeps the feed newest first", () => {
    const s = apply(
      initialLiveState,
      makeUpdate("opened"),
      makeUpdate("escalated", { severity: "CRITICAL" }),
    );
    expect(s.openAlerts["cam1:r1:1"].severity).toBe("CRITICAL");
    expect(s.feed.map((f) => f.event.event)).toEqual(["escalated", "opened"]);

    const closed = apply(s, makeUpdate("closed", { severity: "CRITICAL" }));
    expect(closed.openAlerts).toEqual({});
    expect(closed.feed).toHaveLength(3);
    expect(closed.alertVersion).toBe(3);
  });

  it("ignores duplicate events and out-of-order frames", () => {
    const s = apply(initialLiveState, makeUpdate("opened"), makeUpdate("opened"));
    expect(s.feed).toHaveLength(1);

    const f = apply(initialLiveState, makeFrame(20), makeFrame(10));
    expect(f.frames.cam1.frame).toBe(20);
    // a new run restarts frame numbers: accept it
    expect(apply(f, makeFrame(2, { run_id: "r2" })).frames.cam1.frame).toBe(2);
  });

  it("caps the feed", () => {
    const msgs = Array.from({ length: FEED_LIMIT + 5 }, (_, i) =>
      makeUpdate("opened", { alert_id: `a${i}` }, `e${i}`),
    );
    expect(apply(initialLiveState, ...msgs).feed).toHaveLength(FEED_LIMIT);
  });

  it("records connection status", () => {
    expect(liveReducer(initialLiveState, { type: "status", status: "open" }).status).toBe("open");
  });
});

describe("trackSeverity", () => {
  it("keeps the highest severity per track", () => {
    const m = trackSeverity([
      makeAlert({ alert_id: "a", track_ids: [3, 7], severity: "CRITICAL" }),
      makeAlert({ alert_id: "b", track_ids: [7], severity: "WARNING" }),
    ]);
    expect(m.get(7)).toBe("CRITICAL");
    expect(m.get(3)).toBe("CRITICAL");
  });
});
