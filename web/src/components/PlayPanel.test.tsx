import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { api } from "../api";
import { makeFrame } from "../test/fixtures";
import type { CameraMap } from "../types";
import { cameraLabel, PlayPanel } from "./PlayPanel";

const camera: CameraMap = {
  camera_id: "Sim_NearMiss", has_image: false, image_width_px: null, image_height_px: null,
  scale_px_per_m: null, offset_m: null, view_bounds_m: null, zones: [], can_play: true,
};

describe("PlayPanel", () => {
  afterEach(() => vi.restoreAllMocks());

  it("shows readable names", () => {
    expect(cameraLabel("Sim_DockLaneForklift")).toBe("Dock lane forklift (simulated)");
    expect(cameraLabel("Camera_0025")).toBe("Camera 0025 (video)");
    expect(cameraLabel("Staged_NearMiss")).toBe("Near miss (video, staged)");
    expect(cameraLabel("Dock7")).toBe("Dock7");
  });

  it("starts the run and waits until its first frame arrives", async () => {
    const play = vi.spyOn(api, "play").mockResolvedValue({ camera_id: "Sim_NearMiss", run_id: "demo-1", duration_s: 16 });
    const onPlay = vi.fn();
    const { rerender } = render(<PlayPanel camera={camera} frame={null} onPlay={onPlay} />);
    expect(screen.getByRole("status")).toHaveTextContent("Press Play to watch: Near miss (simulated)");
    await userEvent.click(screen.getByRole("button", { name: /play/i }));
    expect(play).toHaveBeenCalledWith("Sim_NearMiss");
    expect(onPlay).toHaveBeenCalledOnce();
    expect(screen.getByRole("button")).toBeDisabled();
    rerender(<PlayPanel camera={camera} frame={{ ...makeFrame(), run_id: "older" }} onPlay={onPlay} />);
    expect(screen.getByRole("button")).toBeDisabled(); // still the previous run
    rerender(<PlayPanel camera={camera} frame={{ ...makeFrame(), run_id: "demo-1" }} onPlay={onPlay} />);
    await waitFor(() => expect(screen.getByRole("button")).toBeEnabled());
    expect(screen.getByRole("button")).toHaveTextContent("Play again");
  });

  it("says so when it cannot start, and can be tried again", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.spyOn(api, "play").mockRejectedValue(new Error("503"));
    render(<PlayPanel camera={camera} frame={null} onPlay={vi.fn()} />);
    await userEvent.click(screen.getByRole("button"));
    expect(await screen.findByText(/did not start/i)).toBeInTheDocument();
    expect(screen.getByRole("button")).toBeEnabled();
  });
});
