import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { makeAlert, makeFrame, makeUpdate } from "../test/fixtures";
import type { CameraMap } from "../types";
import { CameraFeed } from "./CameraFeed";
import Scene3D from "./Scene3D";
import { ThreatToasts } from "./ThreatToasts";

const camera: CameraMap = {
  camera_id: "cam1", has_image: false, image_width_px: null, image_height_px: null,
  scale_px_per_m: null, offset_m: null, view_bounds_m: [-5, 5, -5, 5], zones: [], has_video: true,
};

describe("CameraFeed", () => {
  const play = vi.fn().mockResolvedValue(undefined);
  const pause = vi.fn();
  beforeEach(() => {
    vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(play);
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(pause);
    vi.clearAllMocks();
  });
  afterEach(() => vi.restoreAllMocks());

  const frame = makeFrame(50);
  frame.objects = frame.objects.map((o) => ({ ...o, box: [10, 20, 110, 220] }));

  it("follows the stream time and marks threatened people", () => {
    const { container, rerender } = render(
      <CameraFeed camera={camera} frame={frame} alerts={[makeAlert({ severity: "CRITICAL" })]} moving speed={1} />,
    );
    expect(container.querySelector("video")!.currentTime).toBe(5);
    expect(play).toHaveBeenCalled();
    expect(container.querySelectorAll(".det")).toHaveLength(3);
    expect(container.querySelectorAll(".det-critical")).toHaveLength(2);
    rerender(<CameraFeed camera={camera} frame={frame} alerts={[]} moving={false} speed={1} />);
    expect(pause).toHaveBeenCalled();
  });

  it("says so when a camera has no video", () => {
    render(<CameraFeed camera={{ ...camera, has_video: false }} frame={frame} alerts={[]} moving speed={1} />);
    expect(screen.getByText(/simulated scenario/)).toBeInTheDocument();
  });
});

it("reports a browser without WebGL, so the page can show the 2D map", () => {
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const onFail = vi.fn();
  render(<Scene3D camera={camera} frame={null} recent={[]} alerts={[]} focus={null} onFail={onFail} />);
  expect(onFail).toHaveBeenCalled();
  vi.restoreAllMocks();
});

it("pop-ups can be opened and dismissed", async () => {
  const u = makeUpdate("opened", { severity: "CRITICAL", source: "forecast" });
  const item = { key: "k", event: u.event, alert: u.alert, receivedAt: 0 };
  const [onShow, onDismiss] = [vi.fn(), vi.fn()];
  render(<ThreatToasts items={[item]} onShow={onShow} onDismiss={onDismiss} />);
  expect(screen.getByRole("alert")).toHaveTextContent("Collision predicted Forklift #3 ↔ person #7");
  await userEvent.click(screen.getByRole("button", { name: "Show" }));
  await userEvent.click(screen.getByRole("button", { name: "Dismiss" }));
  expect(onShow).toHaveBeenCalledWith(item);
  expect(onDismiss).toHaveBeenCalledWith("k");
});
