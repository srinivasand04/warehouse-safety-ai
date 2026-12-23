// Pop-ups, desktop notifications and a sound for new critical alerts, from any camera.
import { useCallback, useEffect, useRef, useState } from "react";
import { describeAlert, metrics } from "./format";
import type { FeedItem } from "./liveState";

export const TOAST_MS = 7000;

/** New critical moments: an alert that opens as critical, or one that turns critical. */
export function isCriticalNews(f: FeedItem): boolean {
  return f.event.severity === "CRITICAL" && f.event.event !== "closed";
}

export type DesktopState = "unsupported" | "off" | "on" | "blocked";

function beep(ctx: AudioContext): void {
  for (const [at, hz] of [[0, 880], [0.18, 660]]) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.frequency.value = hz;
    gain.gain.setValueAtTime(0.15, ctx.currentTime + at);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + at + 0.16);
    osc.connect(gain).connect(ctx.destination);
    osc.start(ctx.currentTime + at);
    osc.stop(ctx.currentTime + at + 0.17);
  }
}

export function useThreatNotifier(feed: FeedItem[]) {
  const [toasts, setToasts] = useState<FeedItem[]>([]);
  const [sound, setSound] = useState(false);
  const [desktop, setDesktop] = useState<DesktopState>(
    "Notification" in window ? (Notification.permission === "denied" ? "blocked" : "off") : "unsupported",
  );
  const seen = useRef(new Set<string>());
  const audio = useRef<AudioContext | null>(null);

  useEffect(() => {
    const news = feed.filter((f) => isCriticalNews(f) && !seen.current.has(f.key));
    // Only the keys that are still in the feed are needed, so this stays small.
    seen.current = new Set(feed.map((f) => f.key));
    const cleared = new Set(feed.filter((f) => f.event.event === "closed").map((f) => f.alert.alert_id));
    if (news.length) {
      const ids = new Set(news.map((n) => n.alert.alert_id));
      setToasts((t) => [...news, ...t.filter((x) => !ids.has(x.alert.alert_id))].slice(0, 3));
      if (sound && audio.current) beep(audio.current);
      if (desktop === "on") {
        for (const n of news) {
          new Notification(`Critical: ${describeAlert(n.alert)}`, {
            body: [n.alert.camera_id, metrics(n.alert)].filter(Boolean).join(" · "),
            tag: n.alert.alert_id,
          });
        }
      }
    }
    setToasts((t) => (t.some((x) => cleared.has(x.alert.alert_id)) ? t.filter((x) => !cleared.has(x.alert.alert_id)) : t));
  }, [feed, sound, desktop]);

  useEffect(() => {
    if (!toasts.length) return;
    const oldest = Math.min(...toasts.map((t) => t.receivedAt));
    const id = setTimeout(
      () => setToasts((t) => t.filter((x) => x.receivedAt + TOAST_MS > Date.now())),
      Math.max(0, oldest + TOAST_MS - Date.now()) + 20,
    );
    return () => clearTimeout(id);
  }, [toasts]);

  const toggleSound = useCallback(() => {
    // Browsers only allow sound that starts with a click, so the context is made here.
    audio.current ??= new AudioContext();
    void audio.current.resume();
    if (!sound) beep(audio.current);
    setSound(!sound);
  }, [sound]);

  const toggleDesktop = useCallback(async () => {
    if (desktop === "on") return setDesktop("off");
    const answer = await Notification.requestPermission();
    setDesktop(answer === "granted" ? "on" : answer === "denied" ? "blocked" : "off");
  }, [desktop]);

  const dismiss = useCallback((key: string) => setToasts((t) => t.filter((x) => x.key !== key)), []);
  return { toasts, dismiss, sound, toggleSound, desktop, toggleDesktop };
}
