import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { api, ApiError, LOGIN_NEEDED } from "./api";
import { CameraFeed } from "./components/CameraFeed";
import { LeadTime } from "./components/LeadTime";
import { LoginGate } from "./components/LoginGate";
import { makeFrame } from "./test/fixtures";
import type { CameraMap, TrackFrame } from "./types";
import { useOnline } from "./useLivePicture";

const camera = { camera_id: "cam1", live: true, zones: [] } as unknown as CameraMap;
const at = (n: number): TrackFrame => ({ ...makeFrame(), frame: n, emitted_at: new Date().toISOString() });

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("LoginGate", () => {
  const session = (logged_in: boolean) =>
    vi.spyOn(api, "session").mockResolvedValue({ login_required: true, logged_in });

  it("hides the dashboard until the password is right", async () => {
    session(false);
    const login = vi.spyOn(api, "login").mockRejectedValueOnce(new ApiError(401, "x"));
    render(<LoginGate>dashboard</LoginGate>);
    await userEvent.type(await screen.findByLabelText("Password"), "wrong{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Wrong password");
    expect(screen.queryByText("dashboard")).toBeNull();
    login.mockRejectedValueOnce(new ApiError(429, "x"));
    await userEvent.click(screen.getByRole("button", { name: "Log in" }));
    expect(await screen.findByText(/Wait a minute/)).toBeInTheDocument();
    login.mockResolvedValueOnce({} as Response);
    await userEvent.click(screen.getByRole("button", { name: "Log in" }));
    expect(await screen.findByText("dashboard")).toBeInTheDocument();
  });

  it("asks again when the session ends", async () => {
    session(true);
    render(<LoginGate>dashboard</LoginGate>);
    await screen.findByText("dashboard");
    act(() => void window.dispatchEvent(new Event(LOGIN_NEEDED)));
    expect(screen.getByLabelText("Password")).toBeInTheDocument();
  });
});

describe("live camera", () => {
  const view = (frame: TrackFrame) => (
    <CameraFeed camera={camera} frame={frame} alerts={[]} moving speed={1} large />
  );

  it("draws the boxes of the picture that is visible, and skips pictures it has no time for", async () => {
    const { rerender } = render(view(at(1)));
    const img = () => screen.getByAltText<HTMLImageElement>("Live camera");
    expect(img().src).toMatch(/\/cameras\/cam1\/pictures\/r1\/1$/);
    expect(document.querySelector("svg")).toBeNull(); // no boxes before the picture
    rerender(view(at(2)));
    rerender(view(at(3)));
    expect(img().src).toMatch(/\/1$/); // still loading the first one
    fireEvent.load(img());
    expect(document.querySelector("svg")).not.toBeNull();
    await waitFor(() => expect(img().src).toMatch(/\/3$/)); // 2 is skipped
  });

  it("goes on after a picture that failed", () => {
    const { rerender } = render(view(at(1)));
    fireEvent.error(screen.getByAltText("Live camera"));
    rerender(view(at(2)));
    expect(screen.getByAltText<HTMLImageElement>("Live camera").src).toMatch(/\/2$/);
  });

  it("notices a camera that stopped", () => {
    vi.useFakeTimers();
    const { result, rerender } = renderHook(({ f }) => useOnline(camera, f), {
      initialProps: { f: at(1) as TrackFrame | null },
    });
    expect(result.current.online).toBe(true);
    act(() => void vi.advanceTimersByTime(5100));
    expect(result.current.online).toBe(false);
    rerender({ f: at(2) });
    expect(result.current.online).toBe(true);
  });

  it("measures how many pictures per second are checked", () => {
    vi.useFakeTimers();
    const { result, rerender } = renderHook(({ f }) => useOnline(camera, f), { initialProps: { f: at(0) } });
    for (let i = 1; i <= 40; i++) {
      act(() => void vi.advanceTimersByTime(250));
      rerender({ f: { ...at(i), t: i * 0.25 } });
    }
    expect(result.current.fps).toBeCloseTo(4, 1);
  });

  it("never calls a lost or slow camera safe", () => {
    const { rerender } = render(<LeadTime warning={null} seen online={false} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Camera lost");
    expect(screen.queryByText("No collision predicted")).toBeNull();
    rerender(<LeadTime warning={null} seen={false} online={false} />);
    expect(screen.getByRole("alert")).toHaveTextContent("demo.ps1 live");
    rerender(<LeadTime warning={null} seen fps={3.4} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Only 3 pictures per second");
    rerender(<LeadTime warning={null} seen fps={9} />);
    expect(screen.getByText("No collision predicted")).toBeInTheDocument();
  });
});
