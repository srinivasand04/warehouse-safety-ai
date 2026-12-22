import { useEffect, useReducer } from "react";
import { wsUrl } from "./api";
import { initialLiveState, liveReducer, type LiveState } from "./liveState";
import type { LiveMessage } from "./types";

const MAX_BACKOFF_MS = 10_000;

/** Connects to /ws/live and reconnects with exponential backoff (1 s, 2 s, 4 s ... 10 s). */
export function useLiveStream(url: string = wsUrl("/ws/live")): LiveState {
  const [state, dispatch] = useReducer(liveReducer, initialLiveState);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let backoff = 1000;
    let stopped = false;

    const connect = () => {
      dispatch({ type: "status", status: "connecting" });
      ws = new WebSocket(url);
      ws.onopen = () => {
        backoff = 1000;
        dispatch({ type: "status", status: "open" });
      };
      ws.onmessage = (e: MessageEvent<string>) => {
        try {
          dispatch({ type: "message", msg: JSON.parse(e.data) as LiveMessage });
        } catch (err) {
          console.warn("Bad live message", err);
        }
      };
      ws.onclose = () => {
        dispatch({ type: "status", status: "closed" });
        if (stopped) return;
        timer = setTimeout(connect, backoff);
        backoff = Math.min(backoff * 2, MAX_BACKOFF_MS);
      };
    };
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      ws?.close();
    };
  }, [url]);

  return state;
}
