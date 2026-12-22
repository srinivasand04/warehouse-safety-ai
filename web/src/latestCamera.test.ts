import { latestCamera } from "./liveState";
import { makeFrame } from "./test/fixtures";

describe("latestCamera", () => {
  it("follows the camera that sent the newest frame", () => {
    const a = makeFrame(1, { camera_id: "a", emitted_at: "2026-12-21T10:00:00Z" });
    const b = makeFrame(1, { camera_id: "b", emitted_at: "2026-12-21T10:00:05Z" });
    expect(latestCamera({})).toBe("");
    expect(latestCamera({ b, a })).toBe("b");
    expect(latestCamera({ b, a: { ...a, emitted_at: "2026-12-21T10:00:09Z" } })).toBe("a");
  });
});
