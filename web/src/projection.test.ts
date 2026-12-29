import { currentWarning } from "./leadTime";
import { projectPoint, projectPolygon } from "./projection";
import { makeFrame, makeUpdate } from "./test/fixtures";
import type { CameraPose } from "./types";

// Camera_0025, from NVIDIA's calibration
const pose: CameraPose = {
  position_m: [6.143572278263653, 7.918219957788277, 2.7637959183673475],
  forward: [-0.41979309910848406, -0.8935621214134444, -0.15912413115552135],
  vertical_fov_deg: 35.983396895780565, frame_width_px: 1920, frame_height_px: 1080,
};

it("puts floor points where the camera sees them", () => {
  // Expected pixels: computed in Python with NVIDIA's own homography.
  for (const [x, y, u, v] of [[4.3, -0.76, 585.2, 791], [0, 0, 1321.3, 733.1], [-6, -4.2, 1553.2, 556.4]]) {
    const [pu, pv] = projectPoint(pose, x, y)!;
    expect(Math.hypot(pu - u, pv - v)).toBeLessThan(0.2);
  }
  expect(projectPoint(pose, 7, 10)).toBeNull(); // behind the camera
});

it("cuts an area off behind the camera", () => {
  const lane: [number, number][] = [[-8.7, -4.2], [-6, -4.2], [-6, 12.8], [-8.7, 12.8]];
  expect(projectPolygon(pose, lane).length).toBeGreaterThan(2);
  expect(projectPolygon(pose, lane).flat().every(Number.isFinite)).toBe(true);
  expect(projectPolygon(pose, [[7, 10], [8, 10], [8, 11]])).toEqual([]);
});

it("says how early the first alert for a pair came", () => {
  const item = (id: string, t: number, ttc: number) => {
    const u = makeUpdate("opened", { alert_id: id, end_t: t, min_ttc_s: ttc });
    return { key: id, event: u.event, alert: u.alert, receivedAt: 0 };
  };
  const feed = [item("rule", 5, 1.5), item("forecast", 4, 2.8)];
  expect(currentWarning(feed, makeFrame(30))).toBeNull(); // rewound to before the alert
  expect(currentWarning(feed, makeFrame(50))).toEqual({ trackIds: [3, 7], leadS: 2.8, leftS: expect.closeTo(1.8) });
  expect(currentWarning(feed, makeFrame(90))!.leftS).toBe(0);
  expect(currentWarning(feed, makeFrame(50, { run_id: "r2" }))).toBeNull();
});
