import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi } from "vitest";
import type { AlertQuery } from "../api";
import type { FeedItem } from "../liveState";
import { makeAlert, makeFrame, makeUpdate } from "../test/fixtures";
import type { CameraMap } from "../types";
import { AlertFeed } from "./AlertFeed";
import { FloorMap, mapBounds } from "./FloorMap";
import { HistoryTable } from "./HistoryTable";
import { StatsBar } from "./StatsBar";

const feedItem = (u: ReturnType<typeof makeUpdate>): FeedItem => ({
  key: u.event.event_id,
  event: u.event,
  alert: u.alert,
  receivedAt: 0,
});

describe("AlertFeed", () => {
  it("shows severity, what happened and why", async () => {
    const onSelect = vi.fn();
    const crit = makeUpdate("escalated", { severity: "CRITICAL", min_ttc_s: 0.7 });
    const zone = makeUpdate("opened", {
      alert_id: "cam1:r1:2", seq: 2, kind: "zone", zone: "dock_lane", track_ids: [15],
      reasons: ["person in dock_lane"], min_ttc_s: null, min_distance_m: null,
    });
    render(<AlertFeed items={[feedItem(crit), feedItem(zone)]} onSelect={onSelect} />);

    const items = screen.getAllByRole("listitem");
    expect(items[0]).toHaveClass("sev-critical");
    expect(within(items[0]).getByText("Escalated")).toBeInTheDocument();
    expect(within(items[0]).getByText("Forklift #3 ↔ person #7")).toBeInTheDocument();
    expect(items[0]).toHaveTextContent("TTC 0.7 s");
    expect(within(items[1]).getByText("Person #15 in dock_lane")).toBeInTheDocument();

    await userEvent.click(items[1]);
    expect(onSelect).toHaveBeenCalledWith("cam1:r1:2");
  });

  it("marks forecast alerts", () => {
    const f = makeUpdate("opened", { source: "forecast", horizon_s: 2.5, confidence: 0.8 });
    render(<AlertFeed items={[feedItem(f)]} />);
    expect(screen.getByText("forecast")).toHaveAttribute("title", "looks 2.5 s ahead");
  });

  it("has an empty state", () => {
    render(<AlertFeed items={[]} />);
    expect(screen.getByText(/No alerts yet/)).toBeInTheDocument();
  });
});

describe("StatsBar", () => {
  it("shows per-severity counts and connection status", () => {
    render(
      <StatsBar
        status="open"
        openNow={2}
        stats={{ total: 14, open: 2, by_severity: { CRITICAL: 5, WARNING: 9 }, by_kind: {}, by_source: {}, by_status: {} }}
      />,
    );
    expect(screen.getByLabelText("Critical")).toHaveTextContent("5");
    expect(screen.getByLabelText("Warning")).toHaveTextContent("9");
    expect(screen.getByLabelText("Total alerts")).toHaveTextContent("14");
    expect(screen.getByLabelText("Open now")).toHaveClass("tile-alarm");
    expect(screen.getByRole("status")).toHaveTextContent("Live");
  });
});

describe("FloorMap", () => {
  it("draws the 3 s forecast of moving objects only", () => {
    const frame = makeFrame();
    const future: [number, number][] = [[1, 0], [2, 0]];
    frame.objects = frame.objects.map((o) => ({ ...o, future }));
    render(<FloorMap camera={null} frame={frame} openAlerts={[]} />);
    expect(screen.getByTestId("future-3")).toHaveAttribute("points", "0,0 1,0 2,0");
    expect(screen.queryByTestId("future-7")).toBeNull(); // stands still
    expect(screen.queryByTestId("future-9")).toBeNull(); // operator
    expect(screen.getByText("3 s forecast")).toBeInTheDocument();
  });

  const camera: CameraMap = {
    camera_id: "cam1", has_image: true, image_width_px: 400, image_height_px: 200,
    scale_px_per_m: 20, offset_m: [10, 5], view_bounds_m: [-5, 5, -3, 3],
    zones: [{ name: "lane", polygon_m: [[0, 0], [1, 0], [1, 1]] }],
  };

  it("draws people green, forklifts red, operators grey, and highlights alert tracks", () => {
    const { container } = render(
      <FloorMap
        camera={camera}
        frame={makeFrame()}
        openAlerts={[makeAlert({ severity: "CRITICAL" })]}
      />,
    );
    expect(screen.getByTestId("obj-3")).toHaveClass("obj-forklift");
    expect(screen.getByTestId("obj-7")).toHaveClass("obj-person");
    expect(screen.getByTestId("obj-9")).toHaveClass("obj-operator");
    expect(screen.getByTestId("obj-7").querySelector(".halo-critical")).not.toBeNull();
    expect(screen.getByTestId("obj-9").querySelector(".halo")).toBeNull();
    expect(container.querySelector(".alert-link")).not.toBeNull();
    // moving forklift gets a 1 s heading line; the standing person does not
    expect(screen.getByTestId("obj-3").querySelector(".heading")).not.toBeNull();
    expect(screen.getByTestId("obj-7").querySelector(".heading")).toBeNull();
  });

  it("places the plan image in meters (px = (world + offset) * scale)", () => {
    const { container } = render(<FloorMap camera={camera} frame={null} openAlerts={[]} />);
    const img = container.querySelector("image")!;
    expect(img.getAttribute("x")).toBe("-10");
    expect(img.getAttribute("y")).toBe("-5");
    expect(img.getAttribute("width")).toBe("20");
    expect(img.getAttribute("height")).toBe("10");
    expect(container.querySelector("svg")!.getAttribute("viewBox")).toBe("-6 -4 12 8");
    expect(container.querySelector(".zone polygon")!.getAttribute("points")).toBe("0,0 1,0 1,1");
  });

  it("shows what a test scenario should do, and nothing for a real camera", () => {
    const { rerender } = render(
      <FloorMap camera={{ ...camera, expected: "No alert." }} frame={null} openAlerts={[]} />,
    );
    expect(screen.getByRole("note")).toHaveTextContent("What should happen: No alert.");
    rerender(<FloorMap camera={camera} frame={null} openAlerts={[]} />);
    expect(screen.queryByRole("note")).toBeNull();
  });

  it("falls back to bounds around the objects without a camera config", () => {
    expect(mapBounds(null, makeFrame())).toEqual([-5, 7, -5, 6]);
    expect(mapBounds(null, null)).toEqual([-10, 10, -10, 10]);
  });
});

describe("HistoryTable", () => {
  it("loads alerts, filters by severity and pages", async () => {
    const load = vi.fn(async (q: AlertQuery) => ({
      items: q.severity === "CRITICAL" ? [makeAlert({ severity: "CRITICAL", seq: 4 })] : [makeAlert()],
      total: q.severity === "CRITICAL" ? 1 : 20,
      limit: q.limit ?? 15,
      offset: q.offset ?? 0,
    }));
    render(<HistoryTable cameraId="cam1" refreshKey={0} load={load} />);

    expect(await screen.findByText("1–15 of 20")).toBeInTheDocument();
    expect(load).toHaveBeenLastCalledWith(expect.objectContaining({ camera_id: "cam1", offset: 0 }));

    await userEvent.click(screen.getByText("Older ›"));
    await waitFor(() => expect(load).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 15 })));

    await userEvent.selectOptions(screen.getAllByRole("combobox")[0], "CRITICAL");
    expect(await screen.findByText("1–1 of 1")).toBeInTheDocument();
    expect(load).toHaveBeenLastCalledWith(expect.objectContaining({ severity: "CRITICAL", offset: 0 }));
    expect(screen.getAllByRole("row")[1]).toHaveClass("sev-critical");
  });

  it("shows load errors", async () => {
    render(<HistoryTable refreshKey={0} load={() => Promise.reject(new Error("503"))} />);
    expect(await screen.findByText(/Could not load alerts: 503/)).toBeInTheDocument();
  });
});
